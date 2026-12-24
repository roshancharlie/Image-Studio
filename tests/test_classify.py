import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import image_studio as ims

classify = importlib.import_module("image_studio.classify")  # the package exports a function of the same name


@pytest.fixture
def tiny_tokenizers(monkeypatch, tmp_path):
    """Merge tables small enough to follow by hand."""
    (tmp_path / "merges.txt").write_text("#version: 0.2\nh e\nl l\nhe ll\nhell o</w>\n", "utf-8")
    vocab = {"<pad>": 0, "<eos>": 1, "a": 2, "▁": 3, "a▁": 4, "b": 5, "<0x21>": 6, "<0xC3>": 7, "<0xA9>": 8}
    tokenizer = {"model": {"vocab": vocab, "merges": [["a", "▁"]]}}
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer), "utf-8")
    files = {"clip-merges": tmp_path / "merges.txt", "siglip-tokenizer": tmp_path / "tokenizer.json"}
    monkeypatch.setattr(classify, "fetch", files.get)
    for cached in (classify._clip_vocabulary, classify._gemma_vocabulary, classify._text_features):
        cached.cache_clear()
    yield
    for cached in (classify._clip_vocabulary, classify._gemma_vocabulary, classify._text_features):
        cached.cache_clear()


def test_clip_tokenizer_lowercases_and_merges_learned_pairs_first(tiny_tokenizers):
    # 512 single bytes (alone and ending a word) come first, then one id per merge: "hello</w>" is the 4th merge.
    hello, exclamation = 512 + 3, 256  # "!" is the first byte, here ending its word
    assert classify._clip_ids("Hello  hello!") == [49406, hello, hello, exclamation, 49407]


def test_gemma_tokenizer_marks_spaces_and_spells_unknown_letters_as_bytes(tiny_tokenizers):
    assert classify._gemma_ids("a b!") == [4, 5, 6, 1]  # "a▁", "b", "!" as a byte, end
    assert classify._gemma_ids("é") == [7, 8, 1]  # two UTF-8 bytes
    assert classify._gemma_ids("A B!") == [4, 5, 6, 1]  # lowercased first, as SigLIP 2 was trained


def test_classify_puts_the_best_label_first(monkeypatch, tiny_tokenizers):
    beach, office = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    sent = []

    def text_model(names, inputs):
        sent.append(inputs["input_ids"])
        return [np.stack([beach, office])]

    nets = {
        "clip-image": SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="pixel_values")],
                                      run=lambda names, inputs: [np.array([[0.1, 0.9]])]),
        "clip-text": SimpleNamespace(run=text_model),
    }
    monkeypatch.setattr(classify, "session", nets.get)
    scores = ims.classify(Image.new("RGB", (300, 200)), ["a beach", "an office"])
    assert list(scores) == ["an office", "a beach"]
    assert sum(scores.values()) == pytest.approx(1)
    assert scores["an office"] > 0.99  # CLIP's scale of 100 makes a clear gap decisive
    assert sent[0].shape[0] == 2 and (sent[0][:, 0] == 49406).all()  # both prompts, padded to one length


def test_prompts_add_an_article_only_when_the_label_has_none():
    assert classify._prompt("beach") == "a photo of the beach."
    assert classify._prompt("An office") == "a photo of An office."
    assert classify._prompt("theatre") == "a photo of the theatre."


def test_classify_checks_its_input():
    with pytest.raises(ValueError, match="list"):
        ims.classify(Image.new("RGB", (10, 10)), "beach")
    with pytest.raises(ValueError, match="quality"):
        ims.classify(Image.new("RGB", (10, 10)), ["beach"], quality="medium")


def test_merge_stops_when_no_learned_pair_is_left():
    assert classify._merge(list("abab"), {("a", "b"): 0, ("ab", "ab"): 1}) == ["abab"]
    assert classify._merge(list("ba"), {("a", "b"): 0}) == ["b", "a"]


@pytest.fixture
def colour_model(monkeypatch, tiny_tokenizers):
    """The fake image model sees only colour: red and blue frames each match one label."""
    calls = []

    def image_model(names, inputs):
        calls.append(1)
        red, blue = inputs["pixel_values"][0, 0].mean(), inputs["pixel_values"][0, 2].mean()
        return [np.array([[float(red > blue), float(blue > red)]])]

    nets = {
        "clip-image": SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="pixel_values")], run=image_model),
        "clip-text": SimpleNamespace(run=lambda names, inputs: [np.eye(2)]),
    }
    monkeypatch.setattr(classify, "session", nets.get)
    return calls


def test_scenes_split_at_a_cut_and_classify_each_part(colour_model):
    frames = [(i / 30, Image.new("RGB", (64, 48), "red" if i < 30 else "blue")) for i in range(60)]
    found = ims.scenes(frames, ["red", "blue"])
    assert [(s.start, round(s.end, 3)) for s in found] == [(0.0, 0.967), (1.0, 1.967)]
    assert [next(iter(s.scores)) for s in found] == ["red", "blue"]
    assert len(colour_model) == 2  # one frame per second of each scene


def test_scenes_look_more_often_when_asked(colour_model):
    frames = [(i / 30, Image.new("RGB", (64, 48), "red" if i < 30 else "blue")) for i in range(60)]
    assert len(ims.scenes(frames, ["red", "blue"], every=0.5)) == 2 and len(colour_model) == 4


def test_scenes_use_the_heavy_model_when_asked(monkeypatch):
    asked = []
    net = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="pixels")],
                          run=lambda names, inputs: [None, np.array([[0.0, 1.0]])])
    monkeypatch.setattr(classify, "session", lambda name: asked.append(name) or net)
    monkeypatch.setattr(classify, "_text_features", lambda texts, quality: asked.append(quality) or np.eye(2))
    scene, = ims.scenes([(0, Image.new("RGB", (64, 48)))], ["red", "blue"], quality="heavy")
    assert next(iter(scene.scores)) == "blue" and asked == ["heavy", "siglip-image"]


def test_scenes_count_a_new_frame_size_as_a_cut(colour_model):
    frames = [(i / 30, Image.new("RGB", (64, 48) if i < 30 else (96, 48), "red")) for i in range(60)]
    assert len(ims.scenes(frames, ["red", "blue"])) == 2


def test_scenes_ignore_slow_changes(colour_model):
    frames = [(i / 30, Image.new("RGB", (64, 48), (255 - 4 * i, 0, 4 * i))) for i in range(60)]  # a fade
    assert len(ims.scenes(frames, ["red", "blue"])) == 1
