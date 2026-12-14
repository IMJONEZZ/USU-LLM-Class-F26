"""Matched English/Urdu prompt pairs for speculative decoding benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

LanguageCode = Literal["en", "ur"]

SYSTEM_PROMPTS: dict[LanguageCode, str] = {
    "en": (
        "You are a helpful assistant. Give clear, concise answers in simple, "
        "natural English of about one to two short paragraphs."
    ),
    "ur": (
        "آپ ایک مددگار اسسٹنٹ ہیں۔ سادہ اور قدرتی اردو میں ایک سے دو مختصر "
        "پیراگراف میں واضح جواب دیں۔"
    ),
}


@dataclass(frozen=True)
class PromptPair:
    """A semantically matched English and Urdu open-ended prompt."""

    pair_id: str
    category: str
    en: str
    ur: str

    def text_for(self, language: LanguageCode) -> str:
        """Return the prompt string for ``language``."""
        return self.en if language == "en" else self.ur


BENCHMARK_PROMPTS: tuple[PromptPair, ...] = (
    PromptPair(
        pair_id="p01_sleep",
        category="health",
        en=(
            "Explain why getting enough sleep every night is important for students, "
            "and share three simple habits that improve sleep quality."
        ),
        ur=(
            "وضاحت کریں کہ طلبہ کے لیے ہر رات پوری نیند لینا کیوں ضروری ہے، "
            "اور تین آسان عادتیں بتائیں جن سے نیند بہتر ہو سکتی ہے۔"
        ),
    ),
    PromptPair(
        pair_id="p02_solar",
        category="science",
        en=(
            "Explain in simple terms how solar panels turn sunlight into electricity "
            "and why many homes are starting to use them."
        ),
        ur=(
            "آسان الفاظ میں سمجھائیں کہ سولر پینل سورج کی روشنی کو بجلی میں "
            "کیسے بدلتے ہیں اور بہت سے گھر انہیں کیوں استعمال کر رہے ہیں۔"
        ),
    ),
    PromptPair(
        pair_id="p03_tea",
        category="culture",
        en=(
            "Describe how to make a good cup of traditional milk tea at home and "
            "explain why tea is an important part of hospitality."
        ),
        ur=(
            "گھر میں اچھی روایتی دودھ پتی چائے بنانے کا طریقہ بیان کریں اور "
            "بتائیں کہ مہمان نوازی میں چائے کیوں اہم سمجھی جاتی ہے۔"
        ),
    ),
    PromptPair(
        pair_id="p04_internet",
        category="technology",
        en=(
            "Discuss the main benefits and challenges of using the internet for "
            "school learning, giving practical examples."
        ),
        ur=(
            "اسکول کی پڑھائی کے لیے انٹرنیٹ کے استعمال کے اہم فائدے اور مشکلات "
            "بیان کریں، اور عملی مثالیں دیں۔"
        ),
    ),
    PromptPair(
        pair_id="p05_water",
        category="environment",
        en=(
            "Why is clean drinking water becoming scarce in many cities, and what "
            "everyday steps can families take to save water?"
        ),
        ur=(
            "بہت سے شہروں میں صاف پینے کا پانی کیوں کم ہوتا جا رہا ہے، اور "
            "گھرانے پانی بچانے کے لیے روزمرہ کون سے قدم اٹھا سکتے ہیں؟"
        ),
    ),
    PromptPair(
        pair_id="p06_time_mgmt",
        category="education",
        en=(
            "Give practical advice to a college student who struggles to balance "
            "classes, homework, and a part-time job."
        ),
        ur=(
            "ایک کالج کے طالب علم کو عملی مشورے دیں جسے کلاسوں، ہوم ورک اور "
            "پارٹ ٹائم نوکری میں توازن رکھنے میں مشکل پیش آتی ہے۔"
        ),
    ),
    PromptPair(
        pair_id="p07_books_vs_screens",
        category="education",
        en=(
            "Compare reading printed books with reading on a phone or tablet. "
            "What are the advantages and disadvantages of each?"
        ),
        ur=(
            "چھپی ہوئی کتابیں پڑھنے اور فون یا ٹیبلیٹ پر پڑھنے کا موازنہ کریں۔ "
            "دونوں کے کیا فائدے اور نقصانات ہیں؟"
        ),
    ),
    PromptPair(
        pair_id="p08_exercise",
        category="health",
        en=(
            "How does walking for thirty minutes every day help both physical "
            "health and mental mood?"
        ),
        ur=(
            "روزانہ تیس منٹ پیدل چلنا جسمانی صحت اور ذہنی سکون دونوں کے لیے "
            "کس طرح فائدہ مند ہے؟"
        ),
    ),
    PromptPair(
        pair_id="p09_public_transport",
        category="cities",
        en=(
            "Explain how reliable buses and trains improve daily life in a crowded "
            "city for workers and students."
        ),
        ur=(
            "وضاحت کریں کہ ایک مصروف شہر میں قابلِ اعتماد بسیں اور ٹرینیں "
            "ملازمت پیشہ افراد اور طلبہ کی روزمرہ زندگی کو کیسے بہتر بناتی ہیں۔"
        ),
    ),
    PromptPair(
        pair_id="p10_ai_jobs",
        category="technology",
        en=(
            "How are modern AI tools changing office work today, and which human "
            "skills remain most valuable?"
        ),
        ur=(
            "آج کل جدید مصنوعی ذہانت کے آلات دفتری کام کو کیسے بدل رہے ہیں، اور "
            "کون سی انسانی مہارتیں سب سے زیادہ قیمتی رہیں گی؟"
        ),
    ),
    PromptPair(
        pair_id="p11_budget",
        category="finance",
        en=(
            "Outline a simple monthly budget plan for a young person who just "
            "started their first job and wants to build savings."
        ),
        ur=(
            "ایک نوجوان کے لیے سادہ ماہانہ بجٹ کا منصوبہ بتائیں جس نے ابھی پہلی "
            "نوکری شروع کی ہے اور بچت کرنا چاہتا ہے۔"
        ),
    ),
    PromptPair(
        pair_id="p12_story_garden",
        category="storytelling",
        en=(
            "Write a short, warm story about two neighbors who work together to "
            "turn an empty corner of their street into a small garden."
        ),
        ur=(
            "دو پڑوسیوں کے بارے میں ایک مختصر اور دلچسپ کہانی لکھیں جو مل کر "
            "اپنی گلی کے ایک خالی کونے کو چھوٹے سے باغیچے میں بدل دیتے ہیں۔"
        ),
    ),
)


def get_prompts(*, smoke: bool = False) -> tuple[PromptPair, ...]:
    """Return either the 2-pair smoke subset or all 12 benchmark prompt pairs."""
    if smoke:
        return BENCHMARK_PROMPTS[:2]
    return BENCHMARK_PROMPTS
