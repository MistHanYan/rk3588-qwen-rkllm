// RKLLM 1.3.1 benchmark: loads a .rkllm model, runs one prompt from file,
// prints prefill / decode performance reported by the runtime.
// v2: also captures the perf record carried by the RUN_FINISH callback.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <chrono>
#include "rkllm.h"

static LLMHandle g_handle = nullptr;
static RKLLMPerfStat g_perf = {};
static int g_last_gen_tokens = 0;
static bool g_finished = false;

static void take_perf(const RKLLMPerfStat &p) {
    if (p.generate_tokens >= g_last_gen_tokens) {
        g_perf = p;
        g_last_gen_tokens = p.generate_tokens;
    }
}

static int callback(RKLLMResult *result, void * /*userdata*/, LLMCallState state) {
    if (state == RKLLM_RUN_NORMAL) {
        if (result->text) {
            fputs(result->text, stdout);
            fflush(stdout);
        }
        take_perf(result->perf);
    } else if (state == RKLLM_RUN_FINISH) {
        take_perf(result->perf);
        g_finished = true;
        printf("\n[RUN_FINISH]\n");
    } else if (state == RKLLM_RUN_ERROR) {
        printf("\n[RUN_ERROR]\n");
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s model.rkllm prompt.txt [max_new_tokens] [max_context_len]\n", argv[0]);
        return 1;
    }
    const char *model_path = argv[1];
    const char *prompt_path = argv[2];
    int max_new_tokens = (argc > 3) ? atoi(argv[3]) : 256;
    int max_context_len = (argc > 4) ? atoi(argv[4]) : 16384;

    std::ifstream ifs(prompt_path, std::ios::binary);
    if (!ifs) { fprintf(stderr, "cannot open prompt file %s\n", prompt_path); return 1; }
    std::stringstream ss; ss << ifs.rdbuf();
    std::string prompt = ss.str();

    printf("model      : %s\n", model_path);
    printf("prompt file: %s (%zu bytes)\n", prompt_path, prompt.size());
    printf("max_new    : %d, max_context: %d\n", max_new_tokens, max_context_len);

    RKLLMParam param = rkllm_createDefaultParam();
    param.model_path = model_path;
    param.max_context_len = max_context_len;
    param.max_new_tokens = max_new_tokens;
    param.top_k = 1;
    param.top_p = 0.95f;
    param.temperature = 0.0f;
    param.repeat_penalty = 1.0f;
    param.frequency_penalty = 0.0f;
    param.presence_penalty = 0.0f;
    param.skip_special_token = true;
    param.ignore_eos_token = false;
    param.extend_param.base_domain_id = 0;
    param.extend_param.embed_flash = 1;
    param.extend_param.n_batch = 1;

    RKLLMCallback cb = {};
    cb.result_callback = callback;

    auto t_init0 = std::chrono::steady_clock::now();
    int ret = rkllm_init(&g_handle, &param, &cb);
    auto t_init1 = std::chrono::steady_clock::now();
    double init_s = std::chrono::duration<double>(t_init1 - t_init0).count();
    printf("rkllm_init ret=%d (%.2fs)\n", ret, init_s);
    if (ret != 0) return 2;

    RKLLMInput input;
    memset(&input, 0, sizeof(input));
    input.input_type = RKLLM_INPUT_PROMPT;
    input.role = "user";
    input.prompt_input = prompt.c_str();

    RKLLMInferParam infer;
    memset(&infer, 0, sizeof(infer));
    infer.mode = RKLLM_INFER_GENERATE;
    infer.keep_history = 0;
    infer.max_new_tokens = max_new_tokens;

    printf("--- output ---\n");
    auto t0 = std::chrono::steady_clock::now();
    ret = rkllm_run(g_handle, &input, &infer, nullptr);
    auto t1 = std::chrono::steady_clock::now();
    double wall = std::chrono::duration<double>(t1 - t0).count();

    printf("--- perf ---\n");
    printf("run ret            = %d\n", ret);
    printf("wall time          = %.2f s\n", wall);
    printf("prefill tokens     = %d\n", g_perf.prefill_tokens);
    printf("prefill time       = %.2f ms\n", g_perf.prefill_time_ms);
    if (g_perf.prefill_time_ms > 0)
        printf("prefill speed      = %.2f tok/s\n", g_perf.prefill_tokens * 1000.0 / g_perf.prefill_time_ms);
    printf("generate tokens    = %d\n", g_perf.generate_tokens);
    printf("generate time      = %.2f ms\n", g_perf.generate_time_ms);
    if (g_perf.generate_time_ms > 0)
        printf("generate speed     = %.2f tok/s\n", g_perf.generate_tokens * 1000.0 / g_perf.generate_time_ms);
    printf("memory usage       = %.1f MB\n", g_perf.memory_usage_mb);

    rkllm_destroy(g_handle);
    return 0;
}
