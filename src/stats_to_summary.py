"""Generate anonymized American-football summaries from game statistics.

The local entry point filters the game records, formats game statistics, and
optionally compares them with each team's season averages and opponent-allowed
averages. It batches the selected prompt variants and sends them to a Modal A10
Qwen container, then writes completed summaries to numbered JSON files under
``data``. The remote container loads the model once and generates one summary
for each prompt in a batch.
"""

import json
from pathlib import Path

import modal

from stats_dict import STATS_TABLE

# The deployment uses the 14B model quantized to fit on a single A10 GPU.
MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"
ROOT_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT_DIR / "prompts"
TEAM_STATS_PATH = ROOT_DIR / "data" / "team_stats.json"
GAMES_PATH = ROOT_DIR / "data" / "games.json"
OUTPUT_PATH = ROOT_DIR / "data"
TEAM_STATS_LOOKUP: dict[str, dict[str, dict[str, object]]] | None = None

# Each pair is (game-only prompt, season-aware prompt). Season-aware output is
# omitted for a game if either team's season record is unavailable.
PROMPT_FILES = (("professional_game_comp", "professional_season_comp"),)
GAMES_PER_BATCH = 8


def _spread_magnitude(formatted_spread: str | None) -> float | None:
    """Return the absolute point spread parsed from its formatted string."""
    try:
        return abs(float(formatted_spread.rsplit(maxsplit=1)[-1]))
    except AttributeError, IndexError, ValueError:
        return None


def filter_game_stats(
    game_stats: dict[str, list[dict[str, object]]],
) -> dict[str, list[dict[str, object]]]:
    """Clean box-score fields before serializing them into model prompts.

    The filter drops categories with little value for the summaries, applies
    minimum thresholds to rare events, extracts penalty yards when CFBD supplies
    a combined count-and-yards value, and removes interception/kick-return
    touchdowns from ``defensiveTDs`` to avoid counting those scores twice.
    Team keys and the list-of-stat-records structure are retained.
    """
    always_excluded = {
        "puntReturns",
        "kickReturnYards",
        "kickReturns",
        "kickingPoints",
        "interceptionYards",
        "totalFumbles",
        "tackles",
        "qbHurries",
        "passesDeflected",
        "firstDowns",
        "fumblesRecovered",
        "turnovers",
    }
    minimum_values = {
        "puntReturnYards": 30,
        "puntReturnTDs": 1,
        "kickReturnTDs": 1,
        "interceptionTDs": 1,
        "passesIntercepted": 1,
    }

    def as_number(value: object) -> float:
        """Convert a box-score value to float, treating invalid values as zero."""
        # CFBD box-score values may arrive as numeric strings.
        try:
            return float(value)
        except TypeError, ValueError:
            return 0.0

    filtered = {}
    for team, stats in game_stats.items():
        # Keep the original return touchdowns for the defensive-TD adjustment.
        values = {stat.get("category"): as_number(stat.get("stat")) for stat in stats}
        team_stats = []
        for stat in stats:
            category = stat.get("category")
            value = as_number(stat.get("stat"))
            if category in always_excluded:
                continue
            if category in minimum_values and value < minimum_values[category]:
                continue
            if category == "totalPenaltiesYards":
                # CFBD may encode this as "penalties-yards"; retain only yards.
                updated_stat = dict(stat)
                raw_value = stat.get("stat")
                if isinstance(raw_value, str) and "-" in raw_value:
                    yardage = raw_value.rsplit("-", maxsplit=1)[-1]
                    try:
                        numeric_yardage = float(yardage)
                    except ValueError:
                        pass
                    else:
                        updated_stat["stat"] = (
                            int(numeric_yardage)
                            if numeric_yardage.is_integer()
                            else numeric_yardage
                        )
                team_stats.append(updated_stat)
                continue
            if category == "defensiveTDs":
                # Remove interception and kick return scores already counted elsewhere.
                value = (
                    value
                    - values.get("interceptionTDs", 0)
                    - values.get("kickReturnTDs", 0)
                )
                if value == 0:
                    continue
                updated_stat = dict(stat)
                updated_stat["stat"] = int(value) if value.is_integer() else value
                team_stats.append(updated_stat)
            else:
                team_stats.append(dict(stat))
        filtered[team] = team_stats

    return filtered


def _load_team_stats_lookup() -> dict[str, dict[str, dict[str, object]]]:
    """Read season statistics and index them by team name, then season year."""
    with TEAM_STATS_PATH.open(encoding="utf-8") as stats_file:
        team_records = json.load(stats_file)

    return {team["teamName"]: team["stats"] for team in team_records}


def get_team_season_stats(team_name: str, year: str | int) -> dict[str, object]:
    """Return a team's season record, loading the lookup lazily on first use.

    Raises a descriptive ``KeyError`` when the team/year pair is absent.
    """
    global TEAM_STATS_LOOKUP
    if TEAM_STATS_LOOKUP is None:
        TEAM_STATS_LOOKUP = _load_team_stats_lookup()

    try:
        return TEAM_STATS_LOOKUP[team_name][str(year)]
    except KeyError:
        raise KeyError(f"No season stats found for {team_name!r} in {year}") from None


def _season_stat_ratio(
    season_stats: dict[str, object], numerator_key: str, denominator: str | float
) -> float:
    """Compute a rate from a season stat and a key or constant denominator."""
    numerator = season_stats[numerator_key]
    denominator_value = (
        season_stats[denominator] if isinstance(denominator, str) else denominator
    )
    return float(numerator) / float(denominator_value)


def _round_season_value(value: object) -> object:
    """Round numeric season metrics for readable prompts; retain other values."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(value, 2)
    return value


def game_season_stat_comp(gameStats, team_1_season, team_2_season, table) -> dict:
    """Pair game stats with season averages and the opposing defense's averages.

    ``table`` maps box-score categories to season-stat keys. String entries
    select a direct season value, ``div`` entries define a rate, and two-key
    entries format paired values such as completions-attempts. The result keeps
    anonymized Team 1/Team 2 keys and labels each opponent value as allowed.
    """
    formatted_stats_team_1 = []
    formatted_stats_team_2 = []
    game_names = iter(gameStats)
    team_1_game = next(game_names)
    team_2_game = next(game_names)
    for stat in gameStats[team_1_game]:
        category = stat["category"]
        value = stat["stat"]
        table_value = table[category]
        if table_value is None or "kick" in table_value:
            continue
        else:
            if type(table_value) == str:
                season_avg = team_1_season[table[category]]
                season_avg_opp = team_2_season[table[category] + "Opponent"]
            else:
                if table[category][2] == "div":
                    denominator = table[category][1]
                    opponent_denominator = (
                        f"{denominator}Opponent"
                        if isinstance(denominator, str)
                        else denominator
                    )
                    season_avg = _season_stat_ratio(
                        team_1_season, table[category][0], denominator
                    )
                    season_avg_opp = _season_stat_ratio(
                        team_2_season,
                        table[category][0] + "Opponent",
                        opponent_denominator,
                    )
                else:
                    season_avg = f"{team_1_season[table[category][0]]}-{team_1_season[table[category][1]]}"
                    season_avg_opp = f"{team_2_season[table[category][0] + 'Opponent']}-{team_2_season[table[category][1] + 'Opponent']}"
            formatted_stat = {
                "category": category,
                "game_stat": value,
                "season_avg": _round_season_value(season_avg),
                "team 2 season_avg_allowed": _round_season_value(season_avg_opp),
            }
            formatted_stats_team_1.append(formatted_stat)
    for stat in gameStats[team_2_game]:
        category = stat["category"]
        value = stat["stat"]
        table_value = table[category]
        if table_value is None or "kick" in table_value:
            continue
        else:
            if type(table_value) == str:
                season_avg = team_2_season[table[category]]
                season_avg_opp = team_1_season[table[category] + "Opponent"]
            else:
                if table[category][2] == "div":
                    denominator = table[category][1]
                    opponent_denominator = (
                        f"{denominator}Opponent"
                        if isinstance(denominator, str)
                        else denominator
                    )
                    season_avg = _season_stat_ratio(
                        team_2_season, table[category][0], denominator
                    )
                    season_avg_opp = _season_stat_ratio(
                        team_1_season,
                        table[category][0] + "Opponent",
                        opponent_denominator,
                    )
                else:
                    season_avg = f"{team_2_season[table[category][0]]}-{team_2_season[table[category][1]]}"
                    season_avg_opp = f"{team_1_season[table[category][0] + 'Opponent']}-{team_1_season[table[category][1] + 'Opponent']}"
            formatted_stat = {
                "category": category,
                "game_stat": value,
                "season_avg": _round_season_value(season_avg),
                "team 1 season_avg_allowed": _round_season_value(season_avg_opp),
            }
            formatted_stats_team_2.append(formatted_stat)
    return {"Team 1": formatted_stats_team_1, "Team 2": formatted_stats_team_2}


app = modal.App("stats-to-summary")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch", "transformers", "accelerate", "bitsandbytes")
    # Ship the sibling stats lookup module so the remote class can import it.
    .add_local_python_source("stats_dict")
)


@app.cls(image=image, gpu="A10")
class QwenInference:
    """Run batched football-summary generation on a Modal A10 GPU."""

    @modal.enter()
    def load_model(self) -> None:
        """Load the tokenizer and quantized Qwen weights once in the GPU worker."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        # Left padding lets batched decoder-only generation continue after each prompt.
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Four-bit NF4 weights let the larger instruction model fit on an A10.
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            device_map="auto",
            quantization_config=quantization_config,
        )
        self.model.eval()

    @modal.method()
    def generate_batch(
        self, queries: list[str], system_prompts: list[str]
    ) -> list[str]:
        """Generate one completion per query/prompt pair in a padded batch.

        Both lists must have the same length. Chat formatting and tokenization
        happen together so one Modal call can serve several summary prompts.
        Returned strings contain generated completion tokens only.
        """
        import torch

        if len(queries) != len(system_prompts):
            raise ValueError("queries and system_prompts must have matching lengths")

        # Tokenize all prompt conversations together to use the GPU as a batch.
        messages = [
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query},
            ]
            for query, system_prompt in zip(queries, system_prompts)
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)

        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=512)

        # Slice after the padded prompt width, then decode each result separately.
        prompt_width = inputs["input_ids"].shape[1]
        new_tokens = output[:, prompt_width:]
        return self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def _infer_game_batch(game_jobs, inference) -> list[dict]:
    """Flatten prompt requests, infer them together, then regroup by game.

    Each job may have a different number of prompt variants depending on season
    data availability. The saved result associates every generated string with
    its prompt name and restores the original game metadata.
    """
    prompt_requests = [
        request for job in game_jobs for request in job["prompt_requests"]
    ]
    generated_summaries = inference.generate_batch.remote(
        [request[1] for request in prompt_requests],
        [request[2] for request in prompt_requests],
    )

    game_results = []
    result_index = 0
    for job in game_jobs:
        request_count = len(job["prompt_requests"])
        summaries = [
            {
                "name": job["prompt_requests"][offset][0],
                "summary": generated_summaries[result_index + offset],
            }
            for offset in range(request_count)
        ]
        result_index += request_count

        game = job["game"]
        game_results.append(
            {
                "game_id": game["game_id"],
                "teams": game["teams"],
                "year": game["year"],
                "formattedGameSpread": job["spread"],
                "gameTotal": float(job["game_total"]),
                "provider": job["provider"],
                "summaries": summaries,
            }
        )

    return game_results


@app.local_entrypoint()
def main() -> None:
    """Filter games, assemble prompt jobs, and save batched summaries.

    A game must be from 2016 or later and have betting spread/total data with an
    absolute spread no greater than 7.5. The current loop also skips the first
    2163 eligible games, allowing a run to continue after an earlier batch.
    Results are written in numbered chunks so completed work is persisted while
    later games are still processing.
    """
    with GAMES_PATH.open(encoding="utf-8") as games_file:
        games = json.load(games_file)

    # Load each prompt once so the loop only handles game-specific inputs.
    prompts = {
        prompt_name: (PROMPTS_DIR / f"{prompt_name}.txt").read_text(encoding="utf-8")
        for prompt_pair in PROMPT_FILES
        for prompt_name in prompt_pair
    }
    inference = QwenInference()

    results = []
    total = skipped = summarized = 0
    saved = 40
    pending_games = []

    def save_results() -> None:
        """Write and clear the completed result buffer as one JSON chunk."""
        nonlocal saved, results
        if not results:
            return
        saved += 1
        output_path = OUTPUT_PATH / f"inference_summary_{saved}.json"
        # Persist completed games before starting the next output chunk.
        output_path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        results = []

    def process_pending_games() -> None:
        """Infer the queued games and append their results to the save buffer."""
        nonlocal results
        game_results = _infer_game_batch(pending_games, inference)
        for job, game_result in zip(pending_games, game_results):
            results.append(game_result)
            print(f"Successful: {job['summarized']}")
            print(f"{job['total']} / {len(games)}")
            if job["summarized"] % 100 == 99:
                save_results()
        pending_games.clear()

    for game in games:
        total += 1
        # Betting data is stored as a one-item prediction list in games.json.
        prediction = (game.get("prediction") or [{}])[0]
        spread = prediction.get("formattedGameSpread")
        game_total = prediction.get("gameTotal")
        spread_magnitude = _spread_magnitude(spread)
        if (
            int(game.get("year", 0)) < 2016
            or spread is None
            or game_total is None
            or spread_magnitude is None
            or not 0 <= spread_magnitude <= 7.5
        ):
            skipped += 1
            continue
        summarized += 1
        if summarized <= 2163:
            continue
        # Keep model context limited to gameStats and anonymize its team keys.
        game_stats = filter_game_stats(game["gameStats"])
        anonymized_game_stats = {
            "Team 1": game_stats[game["teams"][0]],
            "Team 2": game_stats[game["teams"][1]],
        }
        game_input = {"gameStats": anonymized_game_stats}
        # Collect the selected game-only and season-aware prompts into one batch.
        prompt_requests = []
        for game_prompt_name, _ in PROMPT_FILES:
            prompt_requests.append(
                (
                    game_prompt_name,
                    json.dumps(game_input, ensure_ascii=False),
                    prompts[game_prompt_name],
                )
            )

        # Add season-aware outputs only when both teams have season records.
        try:
            team_1_season = get_team_season_stats(game["teams"][0], game["year"])
            team_2_season = get_team_season_stats(game["teams"][1], game["year"])
            comparison = game_season_stat_comp(
                game_stats, team_1_season, team_2_season, STATS_TABLE
            )
        except KeyError:
            # Incomplete season records should not prevent game-only summaries.
            comparison = None

        if comparison is not None:
            # The comparison already uses Team 1 and Team 2 instead of names.
            season_input = {"gameStats": comparison}
            for _, season_prompt_name in PROMPT_FILES:
                prompt_requests.append(
                    (
                        season_prompt_name,
                        json.dumps(season_input, ensure_ascii=False),
                        prompts[season_prompt_name],
                    )
                )

        pending_games.append(
            {
                "game": game,
                "spread": spread,
                "game_total": game_total,
                "provider": prediction.get("provider"),
                "prompt_requests": prompt_requests,
                "summarized": summarized,
                "total": total,
            }
        )

        # Three games normally contribute six prompt inputs to this GPU batch.
        if len(pending_games) == GAMES_PER_BATCH:
            process_pending_games()

    # Process any remaining games when the eligible count is not divisible by three.
    if pending_games:
        process_pending_games()
    save_results()


if __name__ == "__main__":
    main()
