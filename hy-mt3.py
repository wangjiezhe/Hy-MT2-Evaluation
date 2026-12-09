import gc
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import xllamacpp as xlc
from datasets import load_dataset
from sacrebleu import corpus_bleu, corpus_chrf

HY_MT2_MODEL_PATH = {
    "1.8B": "/mnt/c/Users/wangjiezhe/.lmstudio/models/tencent/Hy-MT2-1.8B-GGUF/Hy-MT2-1.8B-Q8_0.gguf",
    "7B": "/mnt/c/Users/wangjiezhe/.lmstudio/models/tencent/Hy-MT2-7B-GGUF/Hy-MT2-7B-Q4_K_M.gguf",
}

HY_MT2_MODEL_NAME = {"1.8B": "Hy-MT2-1.8B:Q8_0", "7B": "Hy-MT2-7B:Q4_K_M"}

HY_MT3_MODEL_PATH = {
    "1.8B": "/mnt/c/Users/wangjiezhe/.lmstudio/models/tencent/Hy-MT3-1.8B-GGUF/Hy-MT3-1.8B-Q8_0.gguf",
    "7B": "/mnt/c/Users/wangjiezhe/.lmstudio/models/tencent/Hy-MT3-7B-GGUF/Hy-MT3-7B-Q4_K_M.gguf",
}

HY_MT3_MODEL_NAME = {"1.8B": "Hy-MT3-1.8B:Q8_0", "7B": "Hy-MT3-7B:Q4_K_M"}

TYPE_KV = {
    "F16": xlc.ggml_type.GGML_TYPE_F16,
    "Q8_0": xlc.ggml_type.GGML_TYPE_Q8_0,
    "Q4_0": xlc.ggml_type.GGML_TYPE_Q4_0,
}

PROMPTS = {
    "en": (
        "Translate the following text into Chinese. "
        "Note that you should **only output the translated result without any additional explanation**:\n"
    ),
    "zh": "将以下文本翻译为中文，注意**只需要输出翻译后的结果，不要额外解释**：\n",
}


def load_wmt24pp():
    ds = load_dataset("google/wmt24pp", name="en-zh_CN", split="train")
    sources = [item["source"] for item in ds if not item["is_bad_source"]]
    targets = [[item["target"]] for item in ds if not item["is_bad_source"]]
    if __debug__:
        sources = sources[545:555]
        targets = targets[545:555]
    return sources, targets


class LlamaModel:
    def __init__(self, model_path, type_kv=TYPE_KV["F16"], parallel=1):
        self.model_path = model_path
        self.type_kv = type_kv
        self.parallel = parallel
        self.llm = None

    def __enter__(self):
        params = xlc.CommonParams()

        # Model path
        params.model.path = self.model_path

        # Context and prediction
        params.n_ctx = 10240
        params.n_parallel = self.parallel
        params.flash_attn_type = xlc.llama_flash_attn_type.LLAMA_FLASH_ATTN_TYPE_ENABLED
        params.kv_unified = True
        params.cache_type_k = self.type_kv
        params.cache_type_v = self.type_kv
        params.load_mode = xlc.llama_load_mode.LLAMA_LOAD_MODE_MMAP_MLOCK
        params.n_gpu_layers = -2
        params.ui = False
        params.verbosity = 1

        # CPU threading
        params.cpuparams.n_threads = 12

        # Sampling parameters
        params.sampling.temp = 0.7
        params.sampling.top_k = 20
        params.sampling.top_p = 0.6
        params.sampling.penalty_repeat = 1.05
        params.sampling.seed = 42

        self.llm = xlc.Server(params)

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if getattr(self, "llm", None) is not None:
            del self.llm
            self.llm = None
        gc.collect()
        return False

    def translate(self, text, prompt=PROMPTS["en"]):
        output = self.llm.handle_completions({"prompt": prompt + text})
        pred = output["choices"][0]["text"].strip()
        return pred

    def translate_v1(self, text, prompt=PROMPTS["en"], system_prompt=True):
        message = (
            [
                {"role": "system", "content": prompt},
                {"role": "user", "content": text},
            ]
            if system_prompt
            else [
                {"role": "user", "content": prompt + text},
            ]
        )
        response = self.llm.handle_chat_completions(
            {"max_tokens": 4096, "messages": message}
        )
        pred = response["choices"][0]["message"]["content"].strip()
        return pred


def evaluate():
    sources, targets = load_wmt24pp()
    eng_scores = ""

    parallel = 8
    for quant in ["1.8B", "7B"]:
        for lang in ["en", "zh"]:
            for seperate in [False, True]:
                for cache_type in ["F16", "Q8_0", "Q4_0"]:
                    with LlamaModel(
                        HY_MT3_MODEL_PATH[quant], TYPE_KV[cache_type], parallel
                    ) as model:
                        start_time = time.perf_counter()
                        if parallel <= 1:
                            # predictions = [model.translate(source) for source in sources]
                            predictions = [
                                model.translate_v1(source, system_prompt=seperate)
                                for source in sources
                            ]
                        else:
                            with ThreadPoolExecutor(
                                max_workers=model.parallel
                            ) as executor:
                                translate = partial(
                                    model.translate_v1,
                                    system_prompt=seperate,
                                    prompt=PROMPTS[lang],
                                )
                                predictions = list(executor.map(translate, sources))
                        elapsed_time = time.perf_counter() - start_time
                        minutes, seconds = divmod(round(elapsed_time), 60)
                        if __debug__:
                            for source, pred in zip(sources, predictions):
                                print(source)
                                print(pred)
                                print()
                        bleu_score = corpus_bleu(predictions, targets, tokenize="zh")
                        chrf_score = corpus_chrf(predictions, targets, word_order=2)
                        score = (
                            f"| {HY_MT3_MODEL_NAME[quant]}\t| {cache_type.lower()}\t|"
                            f" {bleu_score.score:.2f}\t| {chrf_score.score:.2f}\t|"
                            f" {'system' if seperate else ' user '} |"
                            f" {lang} |"
                            # f" {parallel} |"
                            f" {minutes:02d}:{seconds:02d} |"
                        )
                        print(score)
                        eng_scores += f"{score}\n"

    print("\nTranslate from English to Chinese:")
    print(eng_scores)


def evaluate2():
    sources, targets = load_wmt24pp()
    eng_scores = ""

    parallel = 8
    cache_type = "Q8_0"
    new_prompts = {
        "en": "Translate the following text into Chinese:\n",
        "zh": "将以下文本翻译为中文：\n",
    }

    for quant in ["1.8B", "7B"]:
        for lang in ["en", "zh"]:
            for seperate in [False, True]:
                with LlamaModel(
                    HY_MT3_MODEL_PATH[quant], TYPE_KV[cache_type], parallel
                ) as model:
                    start_time = time.perf_counter()
                    with ThreadPoolExecutor(max_workers=model.parallel) as executor:
                        translate = partial(
                            model.translate_v1,
                            system_prompt=seperate,
                            prompt=new_prompts[lang],
                        )
                        predictions = list(executor.map(translate, sources))
                    elapsed_time = time.perf_counter() - start_time
                    minutes, seconds = divmod(round(elapsed_time), 60)
                    if __debug__:
                        for source, pred in zip(sources, predictions):
                            print(source)
                            print(pred)
                            print()
                    bleu_score = corpus_bleu(predictions, targets, tokenize="zh")
                    chrf_score = corpus_chrf(predictions, targets, word_order=2)
                    score = (
                        f"| {HY_MT3_MODEL_NAME[quant]}\t| {cache_type.lower()}\t|"
                        f" {bleu_score.score:.2f}\t| {chrf_score.score:.2f}\t|"
                        f" {'system' if seperate else ' user '} |"
                        f" {lang} |"
                        # f" {parallel} |"
                        f" {minutes:02d}:{seconds:02d} |"
                    )
                    print(score)
                    eng_scores += f"{score}\n"

    print("\nTranslate from English to Chinese:")
    print(eng_scores)


def evaluate3():
    sources, targets = load_wmt24pp()

    parallel = 8
    cache_type = "Q8_0"
    new_prompts = {
        "en": "Translate the following text into Chinese:\n",
        "zh": "将以下文本翻译为中文：\n",
    }

    quant = "7B"
    lang = "en"
    seperate = False
    with LlamaModel(HY_MT3_MODEL_PATH[quant], TYPE_KV[cache_type], parallel) as model:
        start_time = time.perf_counter()
        with ThreadPoolExecutor(max_workers=model.parallel) as executor:
            translate = partial(
                model.translate_v1,
                system_prompt=seperate,
                prompt=new_prompts[lang],
            )
            predictions = list(executor.map(translate, sources))
        elapsed_time = time.perf_counter() - start_time
        minutes, seconds = divmod(round(elapsed_time), 60)

        for source, pred, target in zip(sources, predictions, targets):
            print(source)
            print(pred)
            print(target[0])
            print()

        bleu_score = corpus_bleu(predictions, targets, tokenize="zh")
        chrf_score = corpus_chrf(predictions, targets, word_order=2)
        score = (
            f"| {HY_MT3_MODEL_NAME[quant]}\t| {cache_type.lower()}\t|"
            f" {bleu_score.score:.2f}\t| {chrf_score.score:.2f}\t|"
            f" {'system' if seperate else ' user '} |"
            f" {lang} |"
            # f" {parallel} |"
            f" {minutes:02d}:{seconds:02d} |"
        )
        print(score)


def evaluate4():
    sources, targets = load_wmt24pp()

    parallel = 8
    cache_type = "F16"

    quant = "7B"
    lang = "en"
    seperate = False
    with LlamaModel(HY_MT3_MODEL_PATH[quant], TYPE_KV[cache_type], parallel) as model:
        start_time = time.perf_counter()
        with ThreadPoolExecutor(max_workers=model.parallel) as executor:
            translate = partial(
                model.translate_v1,
                system_prompt=seperate,
                prompt=PROMPTS[lang],
            )
            predictions = list(executor.map(translate, sources))
        elapsed_time = time.perf_counter() - start_time
        minutes, seconds = divmod(round(elapsed_time), 60)

        for source, pred, target in zip(sources, predictions, targets):
            print(source)
            print(pred)
            print(target[0])
            print()

        bleu_score = corpus_bleu(predictions, targets, tokenize="zh")
        chrf_score = corpus_chrf(predictions, targets, word_order=2)
        score = (
            f"| {HY_MT3_MODEL_NAME[quant]}\t| {cache_type.lower()}\t|"
            f" {bleu_score.score:.2f}\t| {chrf_score.score:.2f}\t|"
            f" {'system' if seperate else ' user '} |"
            f" {lang} |"
            # f" {parallel} |"
            f" {minutes:02d}:{seconds:02d} |"
        )
        print(score)


if __name__ == "__main__":
    # evaluate()
    # evaluate2()
    # evaluate3()
    evaluate4()
