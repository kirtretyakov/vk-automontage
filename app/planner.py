"""План вставок по правилам, без ИИ.

Экран — на фразах со словами-триггерами и там, где на записи экрана что-то менялось.
Сток Pexels — по словарю тем: слово в речи → английский запрос.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .analysis import Phrase, ScreenActivity, Word


@dataclass
class Plan:
    screen: list[tuple[int, int]] = field(default_factory=list)     # (фраза_от, фраза_до)
    broll: list[tuple[int, str]] = field(default_factory=list)      # (слово, запрос)
    drop_phrases: set[int] = field(default_factory=set)
    highlight_words: set[int] = field(default_factory=set)
    source: str = "rules"
    note: str = ""

    def to_json(self) -> dict:
        return {"screen": self.screen, "broll": self.broll, "drop_phrases": sorted(self.drop_phrases),
                "highlight_words": sorted(self.highlight_words),
                "source": self.source, "note": self.note}


def _screen_score(p: Phrase, act: ScreenActivity | None, offset: float, scr_dur: float) -> int | None:
    if act is None:
        return None
    t0, t1 = p.start + offset, p.end + offset
    if t0 < 0 or t1 > scr_dur:
        return None
    return int(min(100, (act.activity(t0, t1) ** 0.5) * 250))


# ── Сток по словарю тем ─────────────────────────────────────────────────
# начало слова → запрос на Pexels (конкретная сцена). Короткие слова, которые легко
# спутать (цель/целый, идея/идёт), — в EXACT целиком.
TOPICS = [
    (("деньг", "денег", "денежн", "заработ", "зарплат", "доход", "рубл", "миллион", "тысяч"), "money cash counting"),
    (("бизнес", "предприним", "компани"), "business meeting office"),
    (("клиент", "заказчик"), "business handshake"),
    (("продаж", "прода", "покупател"), "online payment smartphone"),
    (("реклам", "таргет", "маркетинг", "продвижен"), "social media marketing phone"),
    (("нейросет", "нейронк", "искусствен", "chatgpt", "чатгпт", "gpt"), "artificial intelligence technology"),
    (("вайб", "код", "кодинг", "программ", "разработ", "разработчик", "айти"), "developer typing code on laptop"),
    (("сайт", "лендинг"), "website design on laptop"),
    (("приложени",), "smartphone app interface"),
    (("бот",), "chatbot on smartphone"),
    (("автомат", "робот"), "robotic arm automation"),
    (("телефон", "смартфон", "айфон"), "hand holding smartphone"),
    (("компьютер", "ноутбук", "макбук"), "laptop on desk"),
    (("интернет", "онлайн", "браузер", "гугл", "яндекс", "поиск"), "browsing internet on laptop"),
    (("соцсет", "инстаграм", "вконтакт", "телеграм", "ютуб", "тикток", "сторис"), "scrolling social media phone"),
    (("подписчик", "аудитори", "охват", "просмотр", "лайк"), "social media likes notifications"),
    (("видео", "ролик", "клип", "контент", "блог", "снима", "съемк"), "content creator filming video"),
    (("фото", "фотограф", "камер"), "photographer with camera"),
    (("дизайн",), "graphic designer working"),
    (("книг", "чтени", "прочита", "прочит"), "reading a book"),
    (("дисциплин", "привычк", "режим"), "morning routine discipline"),
    (("спорт", "трениров", "бег", "пробежк"), "workout training gym"),
    (("утро", "утром", "утрен", "рассвет"), "sunrise morning coffee"),
    (("время", "времени", "минут", "часов", "часа"), "clock time passing"),
    (("работ", "офис"), "people working in office"),
    (("учеб", "обучен", "курс", "урок", "студент", "школ"), "student studying with laptop"),
    (("мечт",), "dreaming looking at sky"),
    (("успех", "успеш", "результат", "побед"), "successful man celebrating"),
    (("команд", "сотрудник", "коллег"), "team working together"),
    (("фрилан", "удаленк", "удаленн"), "freelancer working from cafe"),
    (("путешеств", "отпуск", "поездк"), "travel airplane window"),
    (("машин", "автомобил"), "car driving city"),
    (("квартир", "ремонт"), "cozy apartment interior"),
    (("кофе",), "coffee cup"),
    (("магазин", "покупк", "товар", "маркетплейс", "озон", "вайлдберриз", "алиэкспресс"), "online shopping delivery package"),
    (("находк", "посылк", "доставк", "распаков"), "unboxing package"),
    (("ошибк", "ошиба"), "frustrated man at computer"),
    (("проблем", "сложн", "трудн"), "stressed man thinking"),
    (("стресс", "устал", "выгоран"), "tired person at desk"),
    (("здоров", "питани"), "healthy lifestyle"),
    (("мозг", "памят", "думать", "мышлени"), "brain neurons"),
    (("текст", "статья", "статьи", "статью", "статей"), "writing in notebook"),
    (("почт", "письм", "email"), "typing email on laptop"),
    (("календар", "расписани", "график", "планирован", "план"), "calendar planning"),
    (("задач", "список", "чеклист"), "to do list checklist"),
    (("будущ",), "futuristic city"),
    (("кредит", "ипотек"), "credit card payment"),
    (("банк",), "bank building"),
    (("инвест", "акци", "бирж"), "stock market chart"),
    (("крипт", "биткоин"), "cryptocurrency bitcoin"),
    (("тренд", "вирусн"), "trending on social media"),
    (("ребен", "дочк", "сын"), "kids playing"),
    (("семья", "семьи", "семье", "семью", "родител"), "happy family at home"),
]
EXACT = {
    "цель": "goal planning notebook", "цели": "goal planning notebook", "целей": "goal planning notebook",
    "идея": "lightbulb idea", "идеи": "lightbulb idea", "идею": "lightbulb idea", "идей": "lightbulb idea",
    "сон": "sleeping in bed", "сна": "sleeping in bed", "спать": "sleeping in bed",
    "долг": "credit card payment", "долги": "credit card payment", "долгов": "credit card payment",
    "дети": "kids playing", "детей": "kids playing", "ии": "artificial intelligence technology",
}
BROLL_GAP = 6.0       # не чаще раза в 6 с
BROLL_START = 2.0     # не в первые 2 с


def topic_of(word: str) -> str | None:
    w = word.replace("ё", "е")
    if w in EXACT:
        return EXACT[w]
    if len(w) < 3:
        return None
    for stems, query in TOPICS:
        if any(w.startswith(st) for st in stems):
            return query
    return None


def pick_broll(phrases: list[Phrase], screen: list[tuple[int, int]]) -> list[tuple[int, str]]:
    """Вставка на слове из словаря тем, в кусках «голова», раз в 6+ с, каждая тема — один раз."""
    in_screen = {i for a, b in screen for i in range(a, b + 1)}
    out, used, last_t = [], set(), -99.0
    for p in phrases:
        if p.i in in_screen:
            continue
        for w in p.words:
            if w.start < BROLL_START or w.start - last_t < BROLL_GAP or w.filler:
                continue
            q = topic_of(w.clean)
            if q and q not in used:
                out.append((w.i, q))
                used.add(q)
                last_t = w.start
    return out


TRIGGERS = re.compile(
    r"^(смотрит|смотри|видит|видно|вот|тут|здесь|сюда|открыва|нажима|жм|клика|вставля|"
    r"копиру|захож|выбира|пиш|ввож|запуска|показыва|получил|переход|скача|загружа)")


def plan_by_rules(phrases: list[Phrase], act: ScreenActivity | None, offset: float,
                  scr_dur: float, want_broll: bool = False) -> Plan:
    plan = Plan(source="rules", note="Экран по словам-триггерам и активности экрана, сток по словарю тем")
    if act is not None:
        scores = [_screen_score(p, act, offset, scr_dur) for p in phrases]
        known = sorted(s for s in scores if s is not None)
        hi = known[int(len(known) * 0.7)] if known else 101
        flags = []
        for p, sc in zip(phrases, scores):
            trig = any(TRIGGERS.match(w.clean) for w in p.words)
            flags.append(sc is not None and 0 < p.i < len(phrases) - 1 and (trig or (sc >= max(hi, 8))))
        i = 0
        while i < len(flags):
            if flags[i]:
                j = i
                while j + 1 < len(flags) and flags[j + 1]:
                    j += 1
                plan.screen.append((i, j))
                i = j + 1
            else:
                i += 1
    for p in phrases:
        for w in p.words:
            if any(ch.isdigit() for ch in w.text) or len(w.clean) >= 9:
                plan.highlight_words.add(w.i)
                break
    if want_broll:
        plan.broll = pick_broll(phrases, plan.screen)
    return plan


def validate(plan: Plan, phrases: list[Phrase], words: list[Word], has_screen_at) -> Plan:
    """Чистим план: без пересечений, в границах записи экрана, разумные длины."""
    n = len(phrases)
    plan.drop_phrases = {i for i in plan.drop_phrases if 0 <= i < n}
    # не даём выкинуть больше трети ролика
    if len(plan.drop_phrases) > n / 3:
        plan.drop_phrases = set()
    screen = []
    for a, b in sorted(plan.screen):
        a, b = max(0, a), min(n - 1, b)
        if a > b:
            continue
        while a <= b and (a in plan.drop_phrases or not has_screen_at(phrases[a])):
            a += 1
        while b >= a and (b in plan.drop_phrases or not has_screen_at(phrases[b])):
            b -= 1
        if a > b:
            continue
        if screen and a <= screen[-1][1] + 1:
            screen[-1] = (screen[-1][0], max(b, screen[-1][1]))
        else:
            screen.append((a, b))
    plan.screen = screen
    in_screen = {i for a, b in screen for i in range(a, b + 1)}
    word_phrase = {w.i: p.i for p in phrases for w in p.words}
    broll, last_t = [], -99.0
    for wi, q in sorted(plan.broll):
        if wi not in word_phrase or word_phrase[wi] in in_screen or word_phrase[wi] in plan.drop_phrases:
            continue
        t = words[wi].start
        if t < 2.0 or t - last_t < 6.0 or not q.strip():
            continue
        broll.append((wi, q.strip()))
        last_t = t
    plan.broll = broll
    plan.highlight_words = {w for w in plan.highlight_words if 0 <= w < len(words)}
    return plan
