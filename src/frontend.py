"""Gradio interface for updating upcoming-game predictions through chat.

Each browser session keeps an independent conversation for every game. User
messages accumulate into that game's model context, while assistant responses
are kept in the visible chat history only. Switching games restores that game's
history; starting a new hypothesis clears only the selected game's conversation.
The score and language-model work is delegated to :mod:`pipeline`.
"""

from pathlib import Path

import gradio as gr
import modal

from pipeline import load_upcoming_games, run_pipeline

GAMES = load_upcoming_games()
# Radio values are game indexes, so the selected game can be retrieved directly
# from ``GAMES`` without parsing its display label.
GAME_CHOICES = [
    (
        (
            f"{game['teams'][0]} ({round(game['prediction'][0])}) at "
            f"{game['teams'][1]} ({round(game['prediction'][1])})"
        ),
        index,
    )
    for index, game in enumerate(GAMES)
]

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
MODEL_DIR = ROOT_DIR / "models"
UPCOMING_GAMES_PATH = ROOT_DIR / "data" / "upcoming_games.json"

app = modal.App("football-score-prediction-frontend")

# The hosted UI runs the score pipeline on a Modal CPU container. The Qwen
# generation step remains in the separately deployed A10 inference app.
server_image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "fastapi[standard]",
        "gradio>=6.0",
        "joblib",
        "modal>=1.6.4",
        "scikit-learn",
        "sentence-transformers",
        "xgboost",
    )
    .env({"PYTHONPATH": "/root/app/src"})
    .workdir("/root/app")
    .add_local_dir(str(SRC_DIR), remote_path="/root/app/src")
    .add_local_dir(str(MODEL_DIR), remote_path="/root/app/models")
    .add_local_file(
        str(UPCOMING_GAMES_PATH),
        remote_path="/root/app/data/upcoming_games.json",
    )
)


def _chat_turn(
    message: str,
    game_index: int | None,
    conversations: dict[int, dict[str, object]] | None,
) -> tuple[list[dict[str, str]], str, dict[int, dict[str, object]]]:
    """Predict from accumulated context and append the turn to that game's chat.

    The per-session ``conversations`` mapping is keyed by game index. Each entry
    stores both the messages shown in the Chatbot and a plain-text context made
    only from user messages. Assistant output is deliberately omitted from the
    next embedding. The updated mapping is returned as Gradio state so context
    survives game changes within the current browser session.

    Args:
        message: Newly submitted text from the chat textbox.
        game_index: Index of the selected game in ``GAMES``.
        conversations: Session state containing each game's history and context.

    Returns:
        The selected game's updated chat history, an empty textbox value, and
        the updated per-game conversation state.

    Raises:
        gr.Error: If no game is selected or the prediction pipeline fails.
    """
    if game_index is None:
        raise gr.Error("Select a game before sending a message.")
    conversations = dict(conversations or {})
    conversation = dict(conversations.get(game_index, {}))
    history = list(conversation.get("history", []))
    prior_context = str(conversation.get("context", ""))
    if not message or not message.strip():
        return history, "", conversations

    game = GAMES[game_index]
    current_message = message.strip()
    full_context = (
        f"{prior_context}\n\n{current_message}" if prior_context else current_message
    )

    try:
        response, _, _ = run_pipeline(
            full_context,
            game,
            route_query=message.strip(),
        )
    except Exception as error:
        raise gr.Error(
            "Prediction failed. Confirm the hosted frontend and Qwen Modal apps "
            "are deployed, the model files were included in the frontend image, "
            "and both apps use the same Modal environment. "
            f"Details: {error}"
        ) from error

    updated_history = list(history or [])
    updated_history.extend(
        [
            {"role": "user", "content": current_message},
            {"role": "assistant", "content": response},
        ]
    )
    conversations[game_index] = {
        "history": updated_history,
        "context": full_context,
    }
    return updated_history, "", conversations


def _show_game_conversation(
    game_index: int | None,
    conversations: dict[int, dict[str, object]] | None,
) -> tuple[list[dict[str, str]], str]:
    """Restore the selected game's chat after a game-selection change.

    No prediction state is changed here; returning an empty textbox value just
    prevents an unsent draft for one game from appearing while viewing another.
    """
    if game_index is None:
        return [], ""
    conversation = (conversations or {}).get(game_index, {})
    return list(conversation.get("history", [])), ""


def _clear_hypothesis(
    game_index: int | None,
    conversations: dict[int, dict[str, object]] | None,
) -> tuple[list[dict[str, str]], str, dict[int, dict[str, object]]]:
    """Start a fresh hypothesis for one game without affecting other games.

    Removing the selected game's entry clears both its visible message history
    and the accumulated text that will be embedded on the next turn.
    """
    conversations = dict(conversations or {})
    if game_index is not None:
        conversations.pop(game_index, None)
    return [], "", conversations


def build_demo() -> gr.Blocks:
    """Create the Gradio interface and bind callbacks to per-session state."""
    with gr.Blocks(title="Football Score Prediction Chat") as demo:
        gr.Markdown("# Football Score Prediction Chat")
        conversations_state = gr.State({})
        with gr.Row():
            with gr.Column(scale=1, min_width=280):
                game_selector = gr.Radio(
                    choices=GAME_CHOICES,
                    value=GAME_CHOICES[0][1] if GAME_CHOICES else None,
                    label="Game",
                    interactive=True,
                )

            with gr.Column(scale=4):
                chatbot = gr.Chatbot(
                    label="Chatbot",
                    height=540,
                    autoscroll=True,
                )
                with gr.Row():
                    message = gr.Textbox(
                        placeholder="Send a message",
                        label="",
                        show_label=False,
                        scale=8,
                        lines=1,
                        max_lines=4,
                    )
                    send_button = gr.Button("Send", scale=1, variant="primary")
                reset_button = gr.Button("Test New Hypothesis", variant="secondary")

        send_button.click(
            _chat_turn,
            inputs=[message, game_selector, conversations_state],
            outputs=[chatbot, message, conversations_state],
        )
        message.submit(
            _chat_turn,
            inputs=[message, game_selector, conversations_state],
            outputs=[chatbot, message, conversations_state],
        )
        reset_button.click(
            _clear_hypothesis,
            inputs=[game_selector, conversations_state],
            outputs=[chatbot, message, conversations_state],
        )
        game_selector.change(
            _show_game_conversation,
            inputs=[game_selector, conversations_state],
            outputs=[chatbot, message],
        )
    return demo


@app.function(
    image=server_image,
    cpu=2.0,
    memory=4096,
    min_containers=1,
    max_containers=1,
    scaledown_window=300,
)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web_app():
    """Serve the Gradio UI at the Modal deployment's public web URL.

    A single container keeps Gradio's in-memory session state sticky across
    browser requests. The browser communicates with this server; it does not
    need a local Python environment or Modal credentials.
    """
    from fastapi import FastAPI
    from gradio.routes import mount_gradio_app

    demo = build_demo().queue()
    return mount_gradio_app(app=FastAPI(), blocks=demo, path="/")


if __name__ == "__main__":
    # Keep a local launch for development. End users should use the deployed URL.
    build_demo().queue().launch(inbrowser=True)
