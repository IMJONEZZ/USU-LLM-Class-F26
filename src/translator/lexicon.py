import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .dictionary import SpanishLexeme


@dataclass(frozen=True)
class LexicalRequest:
    english_lemma: str
    english_pos: str
    sense_id: int
    spanish: SpanishLexeme


class LexiconError(Exception):
    pass


@lru_cache(maxsize=1)
def irregular_verbs() -> dict[str, str]:
    """Reuse the complete paradigms in the bundled Spanish RGL source."""
    path = Path(__file__).resolve().parents[2] / "gf/rgl/src/spanish/IrregSpa.gf"
    source = path.read_text(encoding="utf-8")
    result = {}
    for match in re.finditer(r"(?ms)^lin ([A-Za-z]+)_V = (.*?)(?=^lin |^})", source):
        expression = match.group(2).strip()
        if expression.endswith(";"):
            result[match.group(1)] = expression[:-1].rstrip()
    return result


@lru_cache(maxsize=1)
def rgl_preposed_adjectives() -> frozenset[tuple[str, str]]:
    """Find explicit preposed English/Spanish pairs in the bundled GF lexica.

    Limit extraction to direct prefA entries and simple, unambiguous Spanish
    forms or DictSpa aliases. Other GF expressions are left to the fallback.
    """
    root = Path(__file__).resolve().parents[2] / "gf/rgl/src/spanish"
    lexicon = (root / "LexiconSpa.gf").read_text(encoding="utf-8")
    dictionary = (root / "DictSpa.gf").read_text(encoding="utf-8")
    aliases: dict[str, set[str]] = {}
    for spanish, english in re.findall(
        r"^\s*lin\s+([^\W\d_]+)_A\s*=\s*L\.([A-Za-z]+)_A\s*;",
        dictionary,
        re.MULTILINE,
    ):
        aliases.setdefault(english, set()).add(spanish)
    pairs = set()
    for english, expression in re.findall(
        r"^\s*([A-Za-z]+)_A\s*=\s*prefA\s*\((.*?)\)\s*;",
        lexicon,
        re.MULTILINE,
    ):
        forms = set(aliases.get(english, ()))
        simple = re.fullmatch(r'(?:regA|regADeg)\s+"([^"\n]+)"', expression)
        repeated = re.match(r'mkA\s+"([^"\n]+)"\s+"\1"(?:\s|$)', expression)
        if simple:
            forms.add(simple.group(1))
        elif repeated:
            forms.add(repeated.group(1))
        pairs.update((english, form) for form in forms)
    return frozenset(pairs)


def gf_string(value: str) -> str:
    # JSON strings use compatible quoting for ordinary GF strings.
    return json.dumps(value, ensure_ascii=False)


def function_name(request: LexicalRequest) -> str:
    payload = json.dumps(
        {
            "en": request.english_lemma,
            "pos": request.english_pos,
            "sense": request.sense_id,
            "es": request.spanish.__dict__,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
    return f"lex_{digest}_{request.spanish.category}"


def runtime_expression(request: LexicalRequest) -> str | None:
    """Use GF literals where they preserve the existing explicit paradigm.

    Verbs and incomplete noun/adjective paradigms remain compiled by GF, so
    its regular and irregular morphology is unchanged.
    """
    word = request.spanish
    if (
        word.category == "N"
        and word.plural
        and word.gender in {"masculine", "feminine"}
    ):
        constructor = "RuntimeMascN" if word.gender == "masculine" else "RuntimeFemN"
        return f"({constructor} {gf_string(word.lemma)} {gf_string(word.plural)})"
    if word.category == "PN":
        return f"(RuntimeProper {gf_string(word.lemma)})"
    if word.category == "Adv":
        return f"(RuntimeAdv {gf_string(word.lemma)})"
    if (
        word.category == "A"
        and word.lemma not in {"bueno", "grande"}
        and word.feminine
        and word.plural
        and word.feminine_plural
        and word.adjective_position in {"before", "after"}
        and re.fullmatch(r"[^\W\d_]+", word.lemma)
    ):
        constructor = (
            "RuntimePreA" if word.adjective_position == "before" else "RuntimeA"
        )
        values = (word.lemma, word.feminine, word.plural, word.feminine_plural)
        return f"({constructor} {' '.join(gf_string(value) for value in values)})"
    return None


def linearization(request: LexicalRequest) -> str:
    word = gf_string(request.spanish.lemma)
    category = request.spanish.category

    if category == "N":
        if request.spanish.gender not in {"masculine", "feminine"}:
            raise LexiconError(f"Missing Spanish gender for {request.spanish.lemma}")

        gender = request.spanish.gender

        if request.spanish.plural:
            plural = gf_string(request.spanish.plural)
            return f"mkN {word} {plural} {gender}"

        return f"mkN {word} {gender}"

    if category == "V2":
        irregular = irregular_verbs().get(request.spanish.lemma)
        verb = f"({irregular})" if irregular else f"(mkV {word})"
        return f"mkV2 {verb}" + (" dative" if request.spanish.personal_a else "")

    if category == "Adv":
        return f"mkAdv {word}"
    if category == "PN":
        return f"mkPN {word} masculine"
    if category == "A":
        if not re.fullmatch(r"[^\W\d_]+", request.spanish.lemma):
            raise LexiconError(
                f"Multiword or annotated Spanish adjective is unsupported: {request.spanish.lemma}"
            )
        if request.spanish.adjective_position not in {"before", "after"}:
            raise LexiconError("Invalid Spanish adjective position")
        if request.spanish.lemma in {"bueno", "grande"}:
            adjective = f"mkA {word}"
        elif (
            request.spanish.feminine
            and request.spanish.plural
            and request.spanish.feminine_plural
        ):
            forms = (
                request.spanish.lemma,
                request.spanish.feminine,
                request.spanish.plural,
                request.spanish.feminine_plural,
                request.spanish.lemma,
            )
            adjective = "mkA " + " ".join(gf_string(form) for form in forms)
        else:
            adjective = f"mkA {word}"
        if request.spanish.adjective_position == "before":
            return f"prefixA ({adjective})"
        return adjective

    raise LexiconError(f"Unsupported GF category: {category}")


def generate_grammar(
    requests: list[LexicalRequest],
    directory: Path,
) -> dict[LexicalRequest, str]:
    directory.mkdir(parents=True, exist_ok=True)

    names, abstract, concrete = render_grammar(requests)
    (directory / "DynamicTranslator.gf").write_text(abstract, encoding="utf-8")
    (directory / "DynamicTranslatorSpa.gf").write_text(concrete, encoding="utf-8")
    return names


def render_grammar(
    requests: list[LexicalRequest],
) -> tuple[dict[LexicalRequest, str], str, str]:
    """Build deterministic source without touching the filesystem."""

    names = {
        request: runtime_expression(request) or function_name(request)
        for request in requests
    }

    abstract_lines = [
        "abstract DynamicTranslator = Grammar, Extend ** {",
        "  flags startcat = S ;",
        "  fun",
        "    RuntimeMascN : String -> String -> N ;",
        "    RuntimeFemN : String -> String -> N ;",
        "    RuntimeProper : String -> PN ;",
        "    RuntimeAdv : String -> Adv ;",
        "    RuntimeA : String -> String -> String -> String -> A ;",
        "    RuntimePreA : String -> String -> String -> String -> A ;",
    ]

    concrete_lines = [
        "concrete DynamicTranslatorSpa of DynamicTranslator =",
        "  GrammarSpa, ExtendSpa **",
        "  open ParadigmsSpa, (C=CommonRomance), BeschSpa, Prelude in {",
        "  lin",
        "    RuntimeMascN sg pl = mkN sg.s pl.s masculine ;",
        "    RuntimeFemN sg pl = mkN sg.s pl.s feminine ;",
        "    RuntimeProper name = mkPN name.s masculine ;",
        "    RuntimeAdv s = mkAdv s.s ;",
        "    RuntimeA m f mp fp = mkA m.s f.s mp.s fp.s m.s ;",
        "    RuntimePreA m f mp fp = prefixA (mkA m.s f.s mp.s fp.s m.s) ;",
    ]

    for request, name in sorted(names.items(), key=lambda item: item[1]):
        if runtime_expression(request) is not None:
            continue
        category = request.spanish.category
        abstract_lines.append(f"    {name} : {category} ;")
        concrete_lines.append(f"    {name} = {linearization(request)} ;")

    abstract_lines.append("}")
    concrete_lines.append("}")

    return names, "\n".join(abstract_lines) + "\n", "\n".join(concrete_lines) + "\n"
