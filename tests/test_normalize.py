from rag.normalize import (
    light_stem,
    normalize_arabic,
    normalize_for_search,
    split_sentences,
    tokenize,
)


def test_alef_variants_fold_to_one_letter():
    forms = ["إجازة", "أجازة", "آجازة", "اجازة"]
    assert {normalize_for_search(form) for form in forms} == {"اجازه"}


def test_diacritics_and_tatweel_are_removed():
    assert normalize_arabic("مُحَمَّدْ") == "محمد"
    assert normalize_arabic("مـــحمد") == "محمد"


def test_arabic_indic_digits_fold():
    assert normalize_arabic("٢١ يومًا") == "21 يوما"


def test_arabic_question_mark_is_not_part_of_the_word():
    assert tokenize("كام يوم إجازة سنوية؟") == ["يوم", "اجاز", "سنوي"]


def test_light_stemmer_matches_inflections():
    stems = {light_stem(word) for word in ["الاجازه", "اجازه", "الاجازات", "باجازه"]}
    assert stems == {"اجاز"}


def test_light_stemmer_keeps_short_words():
    assert light_stem("بيت") == "بيت"
    assert light_stem("يوم") == "يوم"


def test_split_sentences_handles_arabic_terminators():
    text = "هل الإجازة 21 يومًا؟ نعم. تُرحّل 5 أيام فقط!"
    assert split_sentences(text) == ["هل الإجازة 21 يومًا؟", "نعم.", "تُرحّل 5 أيام فقط!"]


def test_split_sentences_does_not_split_decimals():
    assert split_sentences("الزيادة 3.5% هذا العام.") == ["الزيادة 3.5% هذا العام."]


def test_split_sentences_treats_lines_as_boundaries():
    assert split_sentences("- بند أول\n- بند ثانٍ") == ["- بند أول", "- بند ثانٍ"]
