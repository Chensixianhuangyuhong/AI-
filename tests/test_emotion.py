"""
情绪识别测试
"""
import pytest
from backend.main import detect_emotion


class TestEmotionDetection:
    def test_happy(self):
        assert detect_emotion("今天好开心啊哈哈哈！") == "happy"

    def test_sad(self):
        assert detect_emotion("好难过，想哭") == "sad"

    def test_angry(self):
        assert detect_emotion("气死我了，真的很烦") == "angry"

    def test_anxious(self):
        assert detect_emotion("有点紧张，担心明天的事") == "anxious"

    def test_romantic(self):
        assert detect_emotion("爱你，想你了，么么哒") == "romantic"

    def test_neutral(self):
        assert detect_emotion("今天天气不错，适合出门走走") == "neutral"

    def test_mixed(self):
        # 以最强情绪优先
        result = detect_emotion("开心但又有点担心")
        assert result in ("happy", "anxious")

    def test_empty(self):
        assert detect_emotion("") == "neutral"
