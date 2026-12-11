import time

from datasets import load_dataset
from llama_cpp import GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, Llama
from openai import OpenAI
from sacrebleu import corpus_bleu, corpus_chrf
from tqdm import tqdm

MODEL_PATH = {
    "1.8B": "/mnt/c/Users/wangjiezhe/.lmstudio/models/tencent/Hy-MT3-1.8B-GGUF/Hy-MT3-1.8B-Q8_0.gguf",
    "7B": "/mnt/c/Users/wangjiezhe/.lmstudio/models/tencent/Hy-MT3-7B-GGUF/Hy-MT3-7B-Q4_K_M.gguf",
}

MODEL_NAME = {"1.8B": "Hy-MT3-1.8B:Q8_0", "7B": "Hy-MT3-7B:Q4_K_M"}

TYPE_KV = {"F16": GGML_TYPE_F16, "Q8_0": GGML_TYPE_Q8_0, "Q4_0": GGML_TYPE_Q4_0}

USER_PROMPT = """Translate the following text into Chinese.
Note that you should **only output the translated result without any additional explanation**:

"""
ZH_PROMPT = "将以下文本翻译为中文，注意**只需要输出翻译后的结果，不要额外解释**：\n"


class LlamaModel:
    def __init__(self, model_path, type_kv=GGML_TYPE_F16):
        self.model_path = model_path
        self.type_kv = type_kv

    def __enter__(self):
        self.llm = Llama(
            model_path=self.model_path,
            n_ctx=4096,
            n_threads=12,
            n_gpu_layers=-1,
            verbose=False,
            use_mmap=True,
            flash_attn=True,
            offload_kqv=True,
            type_k=self.type_kv,
            type_v=self.type_kv,
        )
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.llm.close()

    def translate(self, text, prompt=USER_PROMPT):
        output = self.llm(
            prompt + text,
            temperature=0.7,
            top_p=0.6,
            top_k=20,
            repeat_penalty=1.05,
        )
        return output["choices"][0]["text"].strip()

    def translate_v1(self, text, prompt=USER_PROMPT, system_prompt=True):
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
        response = self.llm.create_chat_completion_openai_v1(
            messages=message,
            temperature=0.7,
            top_p=0.6,
            top_k=20,
            repeat_penalty=1.05,
        )
        return response.choices[0].message.content


def load_wmt24pp():
    ds = load_dataset("google/wmt24pp", name="en-zh_CN", split="train")
    sources = [item["source"] for item in ds if not item["is_bad_source"]]
    targets = [[item["target"]] for item in ds if not item["is_bad_source"]]
    if __debug__:
        sources = sources[545:555]
        targets = targets[545:555]
    return sources, targets


def evaluate_llama():
    sources, targets = load_wmt24pp()
    eng_scores = ""

    for quant in ["1.8B", "7B"]:
        for cache_type in ["F16", "Q8_0", "Q4_0"]:
            with LlamaModel(MODEL_PATH[quant], TYPE_KV[cache_type]) as model:
                start_time = time.perf_counter()
                # predictions = [model.translate(source) for source in tqdm(sources)]
                predictions = [
                    model.translate_v1(source, system_prompt=True)
                    for source in tqdm(sources)
                ]
                elapsed_time = time.perf_counter() - start_time
                minutes, seconds = divmod(round(elapsed_time), 60)

                bleu_score = corpus_bleu(predictions, targets, tokenize="zh")
                chrf_score = corpus_chrf(predictions, targets, word_order=2)
                score = (
                    f"| {MODEL_NAME[quant]}\t| {cache_type.lower()}\t|"
                    f" {bleu_score.score:.2f}\t| {chrf_score.score:.2f}\t|"
                    f" {minutes:02d}:{seconds:02d} |"
                )
                print(score)
                eng_scores += f"{score}\n"

    print("\nTranslate from English to Chinese:")
    print(eng_scores)


def evaluate2_llama():
    sources, targets = load_wmt24pp()
    eng_scores = ""

    quant = "7B"

    for use_system in [False, True]:
        for cache_type in ["F16", "Q8_0", "Q4_0"]:
            with LlamaModel(MODEL_PATH[quant], TYPE_KV[cache_type]) as model:
                predictions = [
                    model.translate_v1(
                        source, prompt=ZH_PROMPT, system_prompt=use_system
                    )
                    for source in tqdm(sources)
                ]
                bleu_score = corpus_bleu(predictions, targets, tokenize="zh")
                chrf_score = corpus_chrf(predictions, targets, word_order=2)
                score = f"{MODEL_NAME[quant]}\t{cache_type}\t{bleu_score}\t{chrf_score}"
                print(score)
                eng_scores += f"{score}\n"

    print("\nTranslate from English to Chinese:")
    print(eng_scores)


def evaluate3_llama():
    sources, targets = load_wmt24pp()
    eng_scores = ""

    quant = "7B"
    cache_type = "Q4_0"
    for use_system in [False, True]:
        with LlamaModel(MODEL_PATH[quant], TYPE_KV[cache_type]) as model:
            predictions = [
                model.translate_v1(source, system_prompt=use_system)
                for source in tqdm(sources)
            ]
            bleu_score = corpus_bleu(predictions, targets, tokenize="zh")
            chrf_score = corpus_chrf(predictions, targets, word_order=2)
            score = f"{MODEL_NAME[quant]}\t{cache_type}\t{bleu_score}\t{chrf_score}"
            print(score)
            eng_scores += f"{score}\n"

    print("\nTranslate from English to Chinese:")
    print(eng_scores)


def evaluate_vllm():
    sources, targets = load_wmt24pp()
    predictions = []

    client = OpenAI(base_url="http://localhost:8118/v1", api_key="EMPTY")

    for source in tqdm(sources):
        response = client.chat.completions.create(
            model="tencent/Hy-MT3-1.8B",
            messages=[
                # {"role": "user", "content": USER_PROMPT + source},
                {"role": "system", "content": USER_PROMPT},
                {"role": "user", "content": source},
            ],
        )
        predictions.append(response.choices[0].message.content)

    bleu_score = corpus_bleu(predictions, targets, tokenize="zh")
    chrf_score = corpus_chrf(predictions, targets, word_order=2)
    print(f"tencent/Hy-MT3-1.8B\t{bleu_score}\t{chrf_score}")


def evaluate_gemma4():
    sources, targets = load_wmt24pp()
    # sources = sources[200:]
    # targets = targets[200:]
    predictions = []

    client = OpenAI(base_url="http://localhost:1134/v1", api_key="EMPTY")

    try:
        for source, target in zip(sources, targets):
            response = client.chat.completions.create(
                model="unsloth/gemma-4-26B-A4B-it-qat-GGUF",
                messages=[
                    {"role": "system", "content": USER_PROMPT},
                    {"role": "user", "content": source},
                ],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            prediction = response.choices[0].message.content
            predictions.append(prediction)
            print(source)
            print(prediction)
            print(target[0])
            print()
    except KeyboardInterrupt:
        print("\nInterrupted! Calculating scores on available predictions...")
    finally:
        targets = targets[: len(predictions)]
        bleu_score = corpus_bleu(predictions, targets, tokenize="zh")
        chrf_score = corpus_chrf(predictions, targets, word_order=2)
        print(f"unsloth/gemma-4-26B-A4B-it-qat-GGUF\t{bleu_score}\t{chrf_score}")


def evaluate4_llama():
    sources, targets = load_wmt24pp()
    predictions = []

    client = OpenAI(base_url="http://localhost:1234/v1", api_key="EMPTY")

    try:
        for source in tqdm(sources):
            response = client.chat.completions.create(
                model="hy-mt2-30b-a3b",
                messages=[
                    # {"role": "user", "content": ZH_PROMPT + source},
                    {"role": "system", "content": ZH_PROMPT},
                    {"role": "user", "content": source},
                ],
            )
            prediction = response.choices[0].message.content
            predictions.append(prediction)
    except KeyboardInterrupt:
        print("\nInterrupted! Calculating scores on available predictions...")
    finally:
        targets = targets[: len(predictions)]
        bleu_score = corpus_bleu(predictions, targets, tokenize="zh")
        chrf_score = corpus_chrf(predictions, targets, word_order=2)
        print(
            "| Hy-MT2-30B-A3B:Q4_K_M | q8_0 |"
            f" {bleu_score.score:.2f} | {chrf_score.score:.2f} |"
        )


def evaluate5_llama():
    sources, targets = load_wmt24pp()
    eng_scores = ""

    quant = "1.8B"
    # cache_type = "F16"
    # use_system = True
    prompt = (
        # "Translate the following text into Chinese. "
        # "Note that you should **only output the translated result without any additional explanation**:\n"
        "将以下文本翻译为中文："
    )

    for use_system in [False, True]:
        for cache_type in ["F16", "Q8_0", "Q4_0"]:
            with LlamaModel(MODEL_PATH[quant], TYPE_KV[cache_type]) as model:
                start_time = time.perf_counter()
                predictions = [
                    model.translate_v1(source, system_prompt=use_system, prompt=prompt)
                    for source in tqdm(sources)
                ]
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
                    f"| {MODEL_NAME[quant]}\t| {cache_type.lower()}\t|"
                    f" {bleu_score.score:.2f}\t| {chrf_score.score:.2f}\t|"
                    f" {minutes:02d}:{seconds:02d} |"
                )
                print(score)
                eng_scores += f"{score}\n"

    print("\nTranslate from English to Chinese:")
    print(eng_scores)


if __name__ == "__main__":
    # evaluate_llama()
    # evaluate_vllm()
    # evaluate2_llama()
    # evaluate3_llama()
    # evaluate_gemma4()
    evaluate4_llama()
    # evaluate5_llama()
