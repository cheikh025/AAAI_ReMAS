import json
import logging
import os
import regex
import zipfile
import requests
from math import isclose
from typing import Any, List

from .benchmark import Benchmark

logger = logging.getLogger(__name__)


def _make_parent_folder(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def download_raw_math_data(save_folder: str):
    url = "https://www.modelscope.cn/datasets/opencompass/competition_math/resolve/master/data/MATH.zip"
    logger.info(f"Downloading MATH data from {url} ...")
    save_file_path = os.path.join(save_folder, "MATH.zip")

    _make_parent_folder(save_file_path)
    if not os.path.exists(save_file_path):
        response = requests.get(url, stream=True)
        response.raise_for_status()
        with open(save_file_path, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024):
                if chunk:
                    file.write(chunk)

    with zipfile.ZipFile(save_file_path, "r") as zip_ref:
        zip_ref.extractall(save_folder)
    if os.path.exists(save_file_path):
        os.remove(save_file_path)


class MATH(Benchmark):
    """Benchmark class for evaluating mathematical reasoning on the MATH dataset."""

    def __init__(self, path: str = None, mode: str = "all", **kwargs):
        path = os.path.expanduser(path or "~/.ReMAS/data/math")
        super().__init__(name=type(self).__name__, path=path, mode=mode, **kwargs)

    def _load_data_from_folders(self, data_folder: str) -> List[dict]:
        if data_folder is None:
            return None
        data = []
        typ = "train" if "train" in data_folder else "test"
        sub_data_folders = os.listdir(data_folder)
        i = 0
        logger.info(f"loading MATH data from {data_folder} ...")
        for sub_data_folder in sub_data_folders:
            if os.path.isdir(os.path.join(data_folder, sub_data_folder)):
                files = os.listdir(os.path.join(data_folder, sub_data_folder))
                for file in files:
                    if file.endswith(".json"):
                        example = {"id": f"{typ}-{i+1}"}
                        example.update(_load_json(os.path.join(data_folder, sub_data_folder, file)))
                        data.append(example)
                        i += 1
        return data

    def _load_data(self):
        if not os.path.exists(os.path.join(self.path, "MATH")):
            download_raw_math_data(save_folder=self.path)
        data_folder = os.path.join(self.path, "MATH")

        if self.mode == "train" or self.mode == "all":
            self._train_data = self._load_data_from_folders(data_folder=os.path.join(data_folder, "train"))
        if self.mode == "dev" or self.mode == "all":
            self._dev_data = None
        if self.mode == "test" or self.mode == "all":
            self._test_data = self._load_data_from_folders(data_folder=os.path.join(data_folder, "test"))

    def _get_label(self, example: Any) -> Any:
        return example["solution"]

    def _get_id(self, example: Any) -> Any:
        return example["id"]

    def get_input_keys(self):
        return ["problem"]

    def get_output_keys(self):
        return ["solution"]

    def _last_boxed_only_string(self, string: str):
        idx = string.rfind("\\boxed")
        if "\\boxed " in string:
            return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
        if idx < 0:
            idx = string.rfind("\\fbox")
            if idx < 0:
                return None
        i = idx
        right_brace_idx = None
        num_left_braces_open = 0
        while i < len(string):
            if string[i] == "{":
                num_left_braces_open += 1
            if string[i] == "}":
                num_left_braces_open -= 1
                if num_left_braces_open == 0:
                    right_brace_idx = i
                    break
            i += 1
        if right_brace_idx is None:
            return None
        return string[idx: right_brace_idx + 1]

    def _remove_boxed(self, s: str) -> str:
        if "\\boxed " in s:
            left = "\\boxed "
            return s[len(left):]
        left = "\\boxed{"
        assert s[:len(left)] == left and s[-1] == "}"
        return s[len(left):-1]

    def extract_answer(self, text: str) -> str:
        boxed = self._last_boxed_only_string(text)
        if boxed:
            try:
                return self._remove_boxed(boxed)
            except Exception:
                pass
        sentence_end_pattern = r"(?<!\d)[.!?]\s+"
        sentences = regex.split(sentence_end_pattern, text)
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences[-1] if sentences else ""

    def _fix_fracs(self, string: str) -> str:
        substrs = string.split("\\frac")
        new_str = substrs[0]
        if len(substrs) > 1:
            for substr in substrs[1:]:
                new_str += "\\frac"
                if substr[0] == "{":
                    new_str += substr
                else:
                    try:
                        assert len(substr) >= 2
                    except AssertionError:
                        return string
                    a = substr[0]
                    b = substr[1]
                    if b != "{":
                        post_substr = substr[2:] if len(substr) > 2 else ""
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        post_substr = substr[2:] if len(substr) > 2 else ""
                        new_str += "{" + a + "}" + b + post_substr
        return new_str

    def _fix_a_slash_b(self, string: str) -> str:
        parts = string.split("/")
        if len(parts) != 2:
            return string
        try:
            a, b = int(parts[0]), int(parts[1])
            assert string == "{}/{}".format(a, b)
            return "\\frac{" + str(a) + "}{" + str(b) + "}"
        except (AssertionError, ValueError):
            return string

    def _remove_right_units(self, string: str) -> str:
        if "\\text{ " in string:
            splits = string.split("\\text{ ")
            if len(splits) == 2:
                return splits[0]
        return string

    def _fix_sqrt(self, string: str) -> str:
        if "\\sqrt" not in string:
            return string
        splits = string.split("\\sqrt")
        new_string = splits[0]
        for split in splits[1:]:
            if split[0] != "{":
                new_string += "\\sqrt{" + split[0] + "}" + split[1:]
            else:
                new_string += "\\sqrt" + split
        return new_string

    def _strip_string(self, string: str) -> str:
        string = string.replace("\n", "")
        string = string.replace("\\!", "")
        string = string.replace("\\\\", "\\")
        string = string.replace("tfrac", "frac")
        string = string.replace("dfrac", "frac")
        string = string.replace("\\left", "")
        string = string.replace("\\right", "")
        string = string.replace("^{\\circ}", "")
        string = string.replace("^\\circ", "")
        string = string.replace("\\$", "")
        string = self._remove_right_units(string)
        string = string.replace("\\%", "")
        string = string.replace("\%", "")  # noqa: W605
        string = string.replace(" .", " 0.")
        string = string.replace("{.", "{0.")
        if not string:
            return string
        if string[0] == ".":
            string = "0" + string
        if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
            string = string.split("=")[1]
        string = self._fix_sqrt(string)
        string = string.replace(" ", "")
        string = self._fix_fracs(string)
        if string == "0.5":
            string = "\\frac{1}{2}"
        string = self._fix_a_slash_b(string)
        return string

    def is_equiv(self, str1: str, str2: str) -> bool:
        if str1 is None and str2 is None:
            return True
        if str1 is None or str2 is None:
            return False
        try:
            return self._strip_string(str1) == self._strip_string(str2)
        except Exception:
            return str1 == str2

    def is_digit(self, num: Any) -> bool:
        return self.parse_digits(num) is not None

    def parse_digits(self, num: Any) -> float:
        num = regex.sub(",", "", str(num))
        try:
            return float(num)
        except Exception:
            if num.endswith("%"):
                num = num[:-1]
                if num.endswith("\\"):
                    num = num[:-1]
                try:
                    return float(num) / 100
                except Exception:
                    pass
        return None

    def _try_parse_numeric(self, s: Any) -> float:
        val = self.parse_digits(s)
        if val is not None:
            return val
        m = regex.match(r'\\frac\{(-?\d+)\}\{(-?\d+)\}', str(s).strip())
        if m and int(m.group(2)) != 0:
            return int(m.group(1)) / int(m.group(2))
        return None

    def math_equal(self, prediction: Any, reference: Any) -> bool:
        if self.is_equiv(str(prediction), str(reference)):
            return True
        try:
            p = self._try_parse_numeric(prediction)
            r = self._try_parse_numeric(reference)
            if p is not None and r is not None:
                return isclose(p, r, abs_tol=1e-5)
        except Exception:
            pass
        return False

    def evaluate(self, prediction: Any, label: Any) -> dict:
        ground_truth_answer = self.extract_answer(label)
        predicted_answer = self.extract_answer(prediction)
        solve_rate = 1.0 if self.math_equal(predicted_answer, ground_truth_answer) else 0.0
        return {"solve_rate": solve_rate}

    def format_example_for_grounding(self, example: dict) -> str:
        lines = []
        for key in self.get_input_keys():
            if key in example:
                lines.append(f"  {key}: {example[key]}")
        
        if example.get("solution"):
            lines.append(f"  GROUND TRUTH REASONING/SOLUTION: {example['solution']}")
        
        # In MATH, the label is the raw solution string, but we want to show 
        # the final answer extraction to help grounding.
        final_answer = self.extract_answer(self.get_label(example))
        lines.append(f"  GROUND TRUTH FINAL ANSWER: {final_answer}")
        return "\n".join(lines)
