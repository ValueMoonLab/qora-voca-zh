"""Mandarin text normalisation (zh_tn) and its integration in the front end."""

import unittest

from tiny_voca.text import NothingToPronounce, UncoveredText, frontend_fingerprint, phonemize
from tiny_voca.zh_tn import _prepass, normalize


class NormalizeTests(unittest.TestCase):
    VECTORS = (
        ("0", "零"),
        ("5", "五"),
        ("10", "十"),
        ("11", "十一"),
        ("12", "十二"),
        ("19", "十九"),
        ("20", "二十"),
        ("101", "一百零一"),
        ("110", "一百一十"),
        ("112", "一百一十二"),
        ("1000", "一千"),
        ("1001", "一千零一"),
        ("1010", "一千零一十"),
        ("10000", "一万"),
        ("10001", "一万零一"),
        ("10100", "一万零一百"),
        ("100000", "十万"),
        ("100010", "十万零一十"),
        ("110000", "十一万"),
        ("2026", "二千零二十六"),
        ("123456789", "一亿二千三百四十五万六千七百八十九"),
        ("100000000", "一亿"),
        ("100000001", "一亿零一"),
        ("-5", "负五"),
        ("3.14", "三点一四"),
        ("0.05", "零点零五"),
        ("1,299", "一千二百九十九"),
        ("1,299.50", "一千二百九十九点五零"),
        ("2026年12月19日", "二零二六年十二月十九日"),
        ("2026年", "二零二六年"),
        ("2026-12-19", "二零二六年十二月十九日"),
        ("2026/12/19", "二零二六年十二月十九日"),
        ("3月5日", "三月五日"),
        ("8:30", "八点三十分"),
        ("08:05", "八点零五分"),
        ("8:00", "八点"),
        ("20:15", "二十点十五分"),
        ("12:30:15", "十二点三十分十五秒"),
        ("¥1299.50", "一千二百九十九元五角"),
        ("¥100", "一百元"),
        ("$9.99", "九美元九角九分"),
        ("100.50元", "一百元五角"),
        ("3.5元", "三元五角"),
        ("100元", "一百元"),
        ("¥0.5", "五角"),
        ("¥100.05", "一百元零五分"),
        ("50%", "百分之五十"),
        ("3.5%", "百分之三点五"),
        ("5kg", "五千克"),
        ("10km", "十公里"),
        ("37.5℃", "三十七点五摄氏度"),
        ("100m2", "一百平方米"),
        ("500ml", "五百毫升"),
        ("60km/h", "六十公里每小时"),
        ("13800138000", "一三八零零一三八零零零"),
        ("010-12345678", "零一零一二三四五六七八"),
        ("验证码8848", "验证码八八四八"),
        ("验证码8848请查收", "验证码八八四八请查收"),
        ("订单号A12345", "订单号诶一二三四五"),
        ("007", "零零七"),
        ("20261219", "二零二六一二一九"),
        ("3-5", "三到五"),
        ("10~20", "十到二十"),
        ("AI", "诶艾"),
        ("5G", "五吉"),
        ("USB", "优艾斯比"),
        ("你好2026世界", "你好二千零二十六世界"),
        ("他说“你好”，世界。", "他说“你好”，世界。"),
    )

    def test_vectors(self):
        self.assertEqual(len(self.VECTORS), 68)
        for text, expected in self.VECTORS:
            self.assertEqual(normalize(text), expected, text)


class PhonemizeIntegrationTests(unittest.TestCase):
    def test_year_is_spoken_as_cardinal(self):
        self.assertEqual(phonemize("你好2026世界").symbols,
                         phonemize("你好二千零二十六世界").symbols)

    def test_code_is_spoken_digit_by_digit(self):
        self.assertEqual(phonemize("验证码8848请查收").symbols,
                         phonemize("验证码八八四八请查收").symbols)

    def test_date_is_spoken_in_full(self):
        self.assertEqual(phonemize("2026年12月19日").symbols,
                         phonemize("二零二六年十二月十九日").symbols)

    def test_upper_case_initials_are_spoken(self):
        result = phonemize("AI")
        self.assertEqual(result.unknown, ())
        self.assertNotIn("<unk>", result.symbols)

    def test_emoji_is_skipped_and_reported(self):
        result = phonemize("你好😀")
        self.assertEqual(result.symbols, phonemize("你好").symbols)
        self.assertEqual(result.skipped, ("😀",))

    def test_latin_and_kana_are_pronounced_not_refused(self):
        self.assertEqual(phonemize("你好hello").symbols,
                         phonemize("你好艾尺伊艾勒艾勒欧").symbols)
        self.assertEqual(phonemize("こんにちは").symbols,
                         phonemize("扣恩尼七哈").symbols)

    def test_uncovered_text_is_refused(self):
        with self.assertRaises(UncoveredText):
            phonemize("Привет")

    def test_punctuation_only_still_has_nothing_to_pronounce(self):
        with self.assertRaises(NothingToPronounce):
            phonemize("!!! ...")

    def test_fingerprint_is_pinned(self):
        self.assertEqual(frontend_fingerprint(),
                         "e9ee1a97f717506b25463a65833f93b12049e1fcc301a02ef90abc844a4927c6")


class ListRomanMagnitudeTests(unittest.TestCase):
    PREPASS_VECTORS = (
        ("①②③", "1 2 3"),
        ("⑴⑵⑶", "1 2 3"),
        ("⒈⒉⒊", "1 2 3"),
        ("⑩", "10"),
        ("⑳", "20"),
        ("ⒶⒷ", "A B"),
    )

    LIST_VECTORS = (
        ("①②③", "一 二 三"),
        ("⑴⑵⑶", "一 二 三"),
        ("⒈⒉⒊", "一 二 三"),
        ("⑩", "十"),
        ("⑳", "二十"),
        ("ⒶⒷ", "诶 比"),
        ("ⓐⓑ", "诶 比"),
    )

    ROMAN_VECTORS = (
        ("Ⅲ期临床", "三期临床"),
        ("Ⅳ型", "四型"),
        ("Ⅻ", "十二"),
        ("ⅰ", "一"),
        ("Ⅹ", "十"),
        ("III期临床", "三期临床"),
        ("USB", "优艾斯比"),
        ("AI", "诶艾"),
        ("X", "艾克斯"),
    )

    MAGNITUDE_VECTORS = (
        ("2.5万", "二万五千"),
        ("1.2亿", "一亿二千万"),
        ("3千", "三千"),
        ("5百", "五百"),
        ("3百万", "三百万"),
        ("2千万", "二千万"),
        ("1.5亿", "一亿五千万"),
        ("10万", "十万"),
        ("1.23万", "一万二千三百"),
        ("2.555万", "二万五千五百五十"),
        ("1.23456万", "一万二千三百四十五点六"),
        ("3万5", "三万五"),
        ("1亿2千万", "一亿二千万"),
        ("万岁", "万岁"),
        ("千万", "千万"),
        ("3十万", "三十万"),
        ("3十亿", "三十亿"),
        ("3百亿", "三百亿"),
        ("3千亿", "三千亿"),
    )

    def test_prepass_vectors(self):
        for text, expected in self.PREPASS_VECTORS:
            self.assertEqual(_prepass(text).strip(), expected, text)

    def test_list_vectors(self):
        for text, expected in self.LIST_VECTORS:
            self.assertEqual(normalize(text), expected, text)

    def test_roman_vectors(self):
        for text, expected in self.ROMAN_VECTORS:
            self.assertEqual(normalize(text), expected, text)

    def test_magnitude_vectors(self):
        for text, expected in self.MAGNITUDE_VECTORS:
            self.assertEqual(normalize(text), expected, text)

    def test_list_number_phonemize_equivalence(self):
        self.assertEqual(phonemize("①②③").symbols, phonemize("一 二 三").symbols)

    def test_magnitude_phonemize_equivalence(self):
        self.assertEqual(phonemize("2.5万").symbols, phonemize("二万五千").symbols)


class ScoreFractionMathSymbolTests(unittest.TestCase):
    VECTORS = (
        ("比分3:2", "比分三比二"),
        ("25:3", "二十五比三"),
        ("3:0", "三比零"),
        ("9:30", "九点三十分"),
        ("上午9:30", "上午九点三十分"),
        ("1/2", "二分之一"),
        ("3/4的概率", "四分之三的概率"),
        ("100元/月", "一百元每月"),
        ("60公里/小时", "六十公里每小时"),
        ("60km/h", "六十公里每小时"),
        ("3+2=5", "三加二等于五"),
        ("10-3=7", "十减三等于七"),
        ("2×3", "二乘三"),
        ("6÷2", "六除以二"),
        ("2^10", "二的十次方"),
        ("±0.5", "正负零点五"),
        ("+3.5%", "正百分之三点五"),
        ("-2%", "负百分之二"),
        ("3≈3.0", "三约等于三点零"),
        ("5>3", "五大于三"),
        ("2<3", "二小于三"),
        ("3-5", "三到五"),
        ("编号#123", "编号一百二十三号"),
        ("3#楼", "三号楼"),
        ("90°", "九十度"),
        ("25°C", "二十五摄氏度"),
        ("C++", "西加加"),
        ("A&B", "诶和比"),
        ("北京-上海", "北京到上海"),
        ("9:30-10:00", "九点三十分到十点"),
        ("10~20", "十到二十"),
        ("50%~60%", "百分之五十到百分之六十"),
    )

    PHONEMIZE_EQUIVALENTS = (
        ("比分3:2", "比分三比二"),
        ("1/2", "二分之一"),
        ("3+2=5", "三加二等于五"),
    )

    def test_vectors(self):
        for text, expected in self.VECTORS:
            self.assertEqual(normalize(text), expected, text)

    def test_wave_dash_prepass(self):
        self.assertEqual(_prepass("〜"), "~")
        self.assertEqual(normalize("北京〜上海"), "北京到上海")

    def test_phonemize_equivalence(self):
        for text, spoken in self.PHONEMIZE_EQUIVALENTS:
            with self.subTest(text=text):
                self.assertEqual(phonemize(text).symbols, phonemize(spoken).symbols)


class UnitAndLowercaseTests(unittest.TestCase):
    VECTORS = (
        ("16GB", "十六吉字节"),
        ("512MB", "五百一十二兆字节"),
        ("2TB", "二太字节"),
        ("1KB", "一千字节"),
        ("100B", "一百字节"),
        ("2.4GHz", "二点四吉赫兹"),
        ("50Hz", "五十赫兹"),
        ("100W", "一百瓦"),
        ("5kW", "五千瓦"),
        ("220V", "二百二十伏"),
        ("5A", "五安"),
        ("10Ω", "十欧姆"),
        ("3000rpm", "三千转每分钟"),
        ("60mph", "六十英里每小时"),
        ("80dB", "八十分贝"),
        ("1080px", "一千零八十像素"),
        ("5t", "五吨"),
        ("3h", "三小时"),
        ("10min", "十分钟"),
        ("30s", "三十秒"),
        ("500ms", "五百毫秒"),
        ("100kPa", "一百千帕"),
        ("5G", "五吉"),
        ("3g", "三克"),
        ("2L", "二升"),
        ("500ml", "五百毫升"),
        ("5kg", "五千克"),
        ("60km/h", "六十公里每小时"),
        ("100m2", "一百平方米"),
        ("37.5℃", "三十七点五摄氏度"),
        ("-40℃", "负四十摄氏度"),
        ("usb接口", "优艾斯比接口"),
        ("wifi密码", "达布流艾艾弗艾密码"),
        ("app下载", "诶皮皮下载"),
        ("cpu占用", "西皮优占用"),
        ("维生素a", "维生素诶"),
        ("a股", "诶股"),
        ("尾号x", "尾号艾克斯"),
        ("ok", "欧开"),
        ("id", "艾迪"),
        ("http", "艾尺提提皮"),
        ("hello", "艾尺伊艾勒艾勒欧"),
        ("iPhone15", "艾皮艾尺欧恩伊十五"),
        ("application", "诶皮皮艾勒艾西诶提艾欧恩"),
        ("iphone", "艾皮艾尺欧恩伊"),
        ("com", "西欧艾姆"),
    )

    PHONEMIZE_EQUIVALENTS = (
        ("16GB", "十六吉字节"),
        ("usb接口", "优艾斯比接口"),
    )

    def test_vectors(self):
        for text, expected in self.VECTORS:
            self.assertEqual(normalize(text), expected, text)

    def test_phonemize_equivalence(self):
        for text, spoken in self.PHONEMIZE_EQUIVALENTS:
            with self.subTest(text=text):
                self.assertEqual(phonemize(text).symbols, phonemize(spoken).symbols)



class LatinDotSymbolCoverageTests(unittest.TestCase):
    VECTORS = (
        ("hello", "艾尺伊艾勒艾勒欧"),
        ("world", "达布流欧阿尔艾勒迪"),
        ("iPhone15", "艾皮艾尺欧恩伊十五"),
        ("Samsung", "艾斯诶艾姆艾斯优恩吉"),
        ("OK", "欧开"),
        ("usb接口", "优艾斯比接口"),
        ("wifi密码", "达布流艾艾弗艾密码"),
        ("b.com", "比点西欧艾姆"),
        ("a@b.com", "诶艾特比点西欧艾姆"),
        ("邮箱a@b.com", "邮箱诶艾特比点西欧艾姆"),
        ("www.abc.cn", "达布流达布流达布流点诶比西点西恩"),
        ("3.5", "三点五"),
        ("2.4GHz", "二点四吉赫兹"),
        ("x|y", "艾克斯竖线歪"),
        ("a\\b", "诶反斜线比"),
        ("或/和", "或斜线和"),
        ("重点*提示", "重点星号提示"),
        ("a^b", "诶尖号比"),
        ("<注意>", "小于号注意大于号"),
        ("a_b", "诶下划线比"),
        ("`code`", "反引号西欧迪伊反引号"),
        ("$", "美元"),
        ("1/2", "二分之一"),
        ("60km/h", "六十公里每小时"),
        ("100元/月", "一百元每月"),
        ("3+2=5", "三加二等于五"),
        ("2^10", "二的十次方"),
        ("A&B", "诶和比"),
    )

    def test_vectors(self):
        for text, expected in self.VECTORS:
            self.assertEqual(normalize(text), expected, text)

    def test_phonemize_equivalence(self):
        self.assertEqual(phonemize("hello").symbols,
                         phonemize("艾尺伊艾勒艾勒欧").symbols)
        self.assertEqual(phonemize("邮箱a@b.com").symbols,
                         phonemize("邮箱诶艾特比点西欧艾姆").symbols)

    def test_phonemize_hello_no_longer_raises(self):
        result = phonemize("hello")
        self.assertTrue(result.symbols)


class KanaApproximationTests(unittest.TestCase):
    VECTORS = (
        ("こんにちは", "扣恩尼七哈"),
        ("ありがとう", "啊里嘎拖乌"),
        ("カタカナ", "卡他卡那"),
        ("ラーメン", "拉妹恩"),
        ("がっこう", "嘎、扣乌"),
        ("きゃ", "基呀"),
        ("しゅ", "西优"),
        ("ちょ", "七哟"),
        ("ヴ", "乌"),
        ("トヨタ", "拖哟他"),
        ("すし", "苏西"),
        ("こんにちは世界", "扣恩尼七哈世界"),
    )

    RULE_VECTORS = (
        ("ゃゅょ", "呀优哟"),
        ("ぁぃぅぇぉ", "啊衣乌诶哦"),
        ("ァィゥェォ", "啊衣乌诶哦"),
        ("ゎヮ", "哇哇"),
        ("っッ", "、、"),
        ("ー", ""),
    )

    def test_vectors(self):
        for text, expected in self.VECTORS:
            self.assertEqual(normalize(text), expected, text)

    def test_rule_vectors(self):
        for text, expected in self.RULE_VECTORS:
            self.assertEqual(normalize(text), expected, text)

    def test_phonemize_equivalence(self):
        self.assertEqual(phonemize("こんにちは").symbols,
                         phonemize("扣恩尼七哈").symbols)

    def test_long_vowel_phonemizes_without_error(self):
        result = phonemize("ラーメン")
        self.assertTrue(result.symbols)


class BugfixHTests(unittest.TestCase):
    VECTORS = (
        ("1+2+3", "一加二加三"),
        ("50%+50%", "百分之五十加百分之五十"),
        ("1/2+1/3", "二分之一加三分之一"),
        ("A-B", "诶到比"),
        ("C#", "西井号"),
        ("1.2.3", "一点二点三"),
        ("192.168.1.1", "一百九十二点一百六十八点一点一"),
        ("v1.2.3", "维一点二点三"),
        ("1+2+3=6", "一加二加三等于六"),
        ("3+2=5", "三加二等于五"),
        ("2^10", "二的十次方"),
        ("60km/h", "六十公里每小时"),
        ("100元/月", "一百元每月"),
        ("1/2", "二分之一"),
        ("A&B", "诶和比"),
        ("C++", "西加加"),
        ("か\u3099", "嘎"),
        ("カ\u3099", "嘎"),
        ("は\u309a", "趴"),
    )

    def test_vectors(self):
        for text, expected in self.VECTORS:
            self.assertEqual(normalize(text), expected, text)

    def test_phonemize_math_equivalence(self):
        self.assertEqual(phonemize("1+2+3").symbols,
                         phonemize("一加二加三").symbols)

    def test_long_digit_run(self):
        result = normalize("9" * 5000)
        self.assertTrue(result)
        self.assertEqual(result[:10], "九九九九九九九九九九")
        self.assertGreaterEqual(len(result), 5000)

    def test_thirty_digit_run(self):
        result = normalize("9" * 30)
        self.assertTrue(result.startswith("九"))


if __name__ == "__main__":
    unittest.main()
