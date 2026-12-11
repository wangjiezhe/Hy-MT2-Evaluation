import gc
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache, partial

import xllamacpp as xlc
from datasets import load_dataset
from openai import OpenAI, omit
from sacrebleu import corpus_bleu, corpus_chrf
from tqdm import tqdm

LM_MODEL_PATH = "/mnt/c/Users/wangjiezhe/.lmstudio/models"

HY_MT2_MODEL_PATH = {
    "1.8B": f"{LM_MODEL_PATH}/tencent/Hy-MT2-1.8B-GGUF/Hy-MT2-1.8B-Q8_0.gguf",
    "7B": f"{LM_MODEL_PATH}/tencent/Hy-MT2-7B-GGUF/Hy-MT2-7B-Q4_K_M.gguf",
    "30B": f"{LM_MODEL_PATH}/tencent/Hy-MT2-30B-A3B-GGUF/Hy-MT2-30B-A3B-Q4_K_M.gguf",
}

HY_MT2_MODEL_NAME = {"1.8B": "Hy-MT2-1.8B:Q8_0", "7B": "Hy-MT2-7B:Q4_K_M"}

HY_MT3_MODEL_PATH = {
    "1.8B": f"{LM_MODEL_PATH}/tencent/Hy-MT3-1.8B-GGUF/Hy-MT3-1.8B-Q8_0.gguf",
    "7B": f"{LM_MODEL_PATH}/tencent/Hy-MT3-7B-GGUF/Hy-MT3-7B-Q4_K_M.gguf",
    "30B": f"{LM_MODEL_PATH}/tencent/Hy-MT3-30B-A3B-GGUF/Hy-MT3-30B-A3B-Q4_K_M.gguf",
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

SIMPLE_PROMPTS = {
    "en": "Translate the following text into Chinese:\n",
    "zh": "将以下文本翻译为中文：\n",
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
        params.sampling.top_p = 0.8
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
            for system_prompt in [False, True]:
                for cache_type in ["F16", "Q8_0", "Q4_0"]:
                    with LlamaModel(
                        HY_MT3_MODEL_PATH[quant], TYPE_KV[cache_type], parallel
                    ) as model:
                        start_time = time.perf_counter()
                        if parallel <= 1:
                            # predictions = [model.translate(source) for source in sources]
                            predictions = [
                                model.translate_v1(source, system_prompt=system_prompt)
                                for source in sources
                            ]
                        else:
                            with ThreadPoolExecutor(
                                max_workers=model.parallel
                            ) as executor:
                                translate = partial(
                                    model.translate_v1,
                                    system_prompt=system_prompt,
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
                            f" {'system' if system_prompt else ' user '} |"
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
            for system_prompt in [False, True]:
                with LlamaModel(
                    HY_MT3_MODEL_PATH[quant], TYPE_KV[cache_type], parallel
                ) as model:
                    start_time = time.perf_counter()
                    with ThreadPoolExecutor(max_workers=model.parallel) as executor:
                        translate = partial(
                            model.translate_v1,
                            system_prompt=system_prompt,
                            prompt=(
                                new_prompts[lang].strip()
                                if system_prompt
                                else new_prompts[lang]
                            ),
                        )
                        predictions = list(
                            tqdm(executor.map(translate, sources), total=len(sources))
                        )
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
                        f" {'system' if system_prompt else ' user '} |"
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

    quant = "7B"
    lang = "en"
    system_prompt = False
    with LlamaModel(HY_MT3_MODEL_PATH[quant], TYPE_KV[cache_type], parallel) as model:
        start_time = time.perf_counter()
        with ThreadPoolExecutor(max_workers=model.parallel) as executor:
            translate = partial(
                model.translate_v1,
                system_prompt=system_prompt,
                prompt=SIMPLE_PROMPTS[lang],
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
            f" {'system' if system_prompt else ' user '} |"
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
    system_prompt = True
    with LlamaModel(HY_MT3_MODEL_PATH[quant], TYPE_KV[cache_type], parallel) as model:
        start_time = time.perf_counter()
        with ThreadPoolExecutor(max_workers=model.parallel) as executor:
            translate = partial(
                model.translate_v1,
                system_prompt=system_prompt,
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
            f" {'system' if system_prompt else ' user '} |"
            f" {lang} |"
            # f" {parallel} |"
            f" {minutes:02d}:{seconds:02d} |"
        )
        print(score)


def evaluate5():
    sources, targets = load_wmt24pp()
    eng_scores = ""

    # parallel = 8
    cache_type = "F16"

    quant = "7B"
    lang = "en"
    system_prompt = True
    for parallel in [16, 8, 4, 1]:
        with LlamaModel(
            HY_MT3_MODEL_PATH[quant], TYPE_KV[cache_type], parallel
        ) as model:
            start_time = time.perf_counter()
            with ThreadPoolExecutor(max_workers=model.parallel) as executor:
                translate = partial(
                    model.translate_v1,
                    system_prompt=system_prompt,
                    prompt=PROMPTS[lang],
                )
                predictions = list(
                    tqdm(executor.map(translate, sources), total=len(sources))
                )
            elapsed_time = time.perf_counter() - start_time
            minutes, seconds = divmod(round(elapsed_time), 60)

            bleu_score = corpus_bleu(predictions, targets, tokenize="zh")
            chrf_score = corpus_chrf(predictions, targets, word_order=2)
            score = (
                f"| {HY_MT3_MODEL_NAME[quant]}\t| {cache_type.lower()}\t|"
                f" {bleu_score.score:.2f}\t| {chrf_score.score:.2f}\t|"
                f" {'system' if system_prompt else ' user '} |"
                f" {lang} |"
                f" {parallel:>2d} |"
                f" {minutes:02d}:{seconds:02d} |"
            )
            print(score)
            eng_scores += f"{score}\n"

    print("\nTranslate from English to Chinese:")
    print(eng_scores)


def evaluate6():
    sources, targets = load_wmt24pp()

    parallel = 16
    cache_type = "F16"

    quant = "7B"
    lang = "en"
    system_prompt = True
    with LlamaModel(HY_MT3_MODEL_PATH[quant], TYPE_KV[cache_type], parallel) as model:
        start_time = time.perf_counter()
        with ThreadPoolExecutor(max_workers=model.parallel) as executor:
            translate = partial(
                model.translate_v1,
                system_prompt=system_prompt,
                prompt=PROMPTS[lang].strip(),
            )
            predictions = list(
                tqdm(executor.map(translate, sources), total=len(sources))
            )
        elapsed_time = time.perf_counter() - start_time
        minutes, seconds = divmod(round(elapsed_time), 60)

        bleu_score = corpus_bleu(predictions, targets, tokenize="zh")
        chrf_score = corpus_chrf(predictions, targets, word_order=2)
        score = (
            f"| {HY_MT3_MODEL_NAME[quant]}\t| {cache_type.lower()}\t|"
            f" {bleu_score.score:.2f}\t| {chrf_score.score:.2f}\t|"
            f" {'system' if system_prompt else ' user '} |"
            f" {lang} |"
            # f" {parallel} |"
            f" {minutes:02d}:{seconds:02d} |"
        )
        print(score)


@cache
def _get_client(base_url: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key="EMPTY", timeout=300.0)


def evaluate_server(
    model,
    base_url,
    parallel,
    temperature=omit,
    frequency_penalty=omit,
    repetition_penalty=1.0,
    system_prompt=PROMPTS["zh"],
    max_tokens=omit,
    top_p=omit,
    presence_penalty=omit,
):
    sources, targets = load_wmt24pp()
    predictions = [None] * len(sources)

    def translate(source):
        client = _get_client(base_url)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": source},
            ],
            temperature=temperature,
            frequency_penalty=frequency_penalty,
            seed=42,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
                "repetition_penalty": repetition_penalty,
            },
            max_tokens=max_tokens,
            top_p=top_p,
            presence_penalty=presence_penalty,
        )
        return response.choices[0].message.content

    start_time = time.perf_counter()
    with ThreadPoolExecutor(max_workers=parallel) as executor:
        predictions = list(tqdm(executor.map(translate, sources), total=len(sources)))
    elapsed_time = time.perf_counter() - start_time
    minutes, seconds = divmod(round(elapsed_time), 60)

    bleu_score = corpus_bleu(predictions, targets, tokenize="zh")
    chrf_score = corpus_chrf(predictions, targets, word_order=2)
    score = (
        f"| {model}\t| {bleu_score.score:.2f} | {chrf_score.score:.2f} |"
        f"  {minutes:02d}:{seconds:02d} |"
    )
    # print(score)

    return score


def evaluate7():
    score = evaluate_server(
        "hy-mt3-7b",
        "http://localhost:1234/v1",
        parallel=16,
        system_prompt=PROMPTS["en"].strip(),
    )
    print(score)


def evaluate8():
    for prompts in [PROMPTS, SIMPLE_PROMPTS]:
        for lang in ["en", "zh"]:
            print(f"{'two' if prompts is PROMPTS else 'one'} {lang} prompt:")
            score = evaluate_server(
                "tencent/Hy-MT3-1.8B",
                "http://localhost:8128/v1",
                parallel=64,
                system_prompt=prompts[lang].strip(),
                top_p=0.6,
            )
            print(score)


def evaluate9():
    scores = ""
    for top_p in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
        for prompts in [PROMPTS, SIMPLE_PROMPTS]:
            for lang in ["en", "zh"]:
                score = evaluate_server(
                    "tencent/Hy-MT3-1.8B",
                    "http://localhost:8128/v1",
                    parallel=64,
                    system_prompt=prompts[lang].strip(),
                    top_p=top_p,
                )
                score += f" | | {lang}{'(1)' if prompts is SIMPLE_PROMPTS else ''} | {top_p} |"
                print(score)
                scores += f"{score}\n"
    print(scores)


class LlamaModelMoE(LlamaModel):
    def __init__(self, model_path):
        super().__init__(model_path, TYPE_KV["Q8_0"], 8)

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
        params.load_mode = xlc.llama_load_mode.LLAMA_LOAD_MODE_MLOCK
        params.n_gpu_layers = -2
        params.ui = False
        params.verbosity = 1
        params.moe_cache_size = 4864
        params.moe_cache_cpu_share = 0.8

        # CPU threading
        params.cpuparams.n_threads = 16

        # Sampling parameters
        params.sampling.temp = 0.7
        params.sampling.top_k = -1
        params.sampling.top_p = 1.0
        params.sampling.penalty_repeat = 1.0
        params.sampling.seed = 42

        self.llm = xlc.Server(params)

        return self


def evaluate10():
    sources, targets = load_wmt24pp()

    cache_type = "Q8_0"
    quant = "30B"
    lang = "en"
    system_prompt = True
    with LlamaModelMoE(HY_MT2_MODEL_PATH[quant]) as model:
        start_time = time.perf_counter()
        with ThreadPoolExecutor(max_workers=model.parallel) as executor:
            translate = partial(
                model.translate_v1,
                system_prompt=system_prompt,
                prompt=PROMPTS[lang].strip(),
            )
            predictions = list(
                tqdm(executor.map(translate, sources), total=len(sources))
            )
        elapsed_time = time.perf_counter() - start_time
        minutes, seconds = divmod(round(elapsed_time), 60)

        bleu_score = corpus_bleu(predictions, targets, tokenize="zh")
        chrf_score = corpus_chrf(predictions, targets, word_order=2)
        score = (
            f"| {HY_MT2_MODEL_NAME[quant]}\t| {cache_type.lower()}\t|"
            f" {bleu_score.score:.2f}\t| {chrf_score.score:.2f}\t|"
            f" {'system' if system_prompt else ' user '} |"
            f" {lang} |"
            # f" {parallel} |"
            f" {minutes:02d}:{seconds:02d} |"
        )
        print(score)


def evaluate11():
    scores = ""
    for prompts in [PROMPTS, SIMPLE_PROMPTS]:
        for lang in ["en", "zh"]:
            score = evaluate_server(
                "hy-mt2-30b-a3b",
                "http://localhost:1234/v1",
                parallel=8,
                system_prompt=prompts[lang].strip(),
            )
            score += f" {lang}{'(1)' if prompts is SIMPLE_PROMPTS else ''} |"
            print(score)
            scores += f"{score}\n"

    print()
    print(scores)


if __name__ == "__main__":
    # evaluate()
    # evaluate2()
    # evaluate3()
    # evaluate4()
    # evaluate5()
    # evaluate6()
    # evaluate7()
    # evaluate8()
    # evaluate9()
    # evaluate10()
    evaluate11()
