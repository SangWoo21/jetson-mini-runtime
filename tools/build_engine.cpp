// ONNX -> TensorRT 엔진 빌드 (trtexec 대체).
// 사용법: build_engine <model.onnx> <out.engine> [--fp16] [--workspace-mb 512]
//
// 설계 이유
// - 빌드 전용 실행파일: ONNX 파서(libnvonnxparser)는 여기만 링크한다.
//   런타임(bench, run_once)은 파서 없이 .engine만 읽는다 -> 배포 용량 감소.
// - explicit batch: ONNX 모델은 배치 차원이 그래프에 명시되어 있어 이 플래그가 필수.
// - workspace 제한: Xavier NX는 CPU/GPU가 메모리 8GB를 공유. 빌드 중 커널 후보(tactic)
//   측정에 쓰는 임시 메모리를 제한해 OOM을 막는다. 대신 일부 tactic이 제외될 수 있다.
// - FP16은 옵션: 3주차 FP32/FP16 비교에 같은 도구를 쓴다.

#include <NvInfer.h>
#include <NvOnnxParser.h>

#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "minirt/runner.h"  // minirt::Logger 재사용

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: build_engine <model.onnx> <out.engine> [--fp16] [--workspace-mb N]\n";
    return 1;
  }
  std::string onnx_path = argv[1], out_path = argv[2];
  bool fp16 = false;
  size_t workspace_mb = 512;
  for (int i = 3; i < argc; ++i) {
    std::string k = argv[i];
    if (k == "--fp16") fp16 = true;
    else if (k == "--workspace-mb" && i + 1 < argc) workspace_mb = std::stoul(argv[++i]);
  }

  try {
    minirt::Logger logger;
    // 선언 순서 = 생성 순서, 해제는 역순 (parser가 network를 참조하므로 network보다 먼저 해제).
    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
    if (!builder) throw std::runtime_error("createInferBuilder failed");

    const auto flags = 1U << static_cast<uint32_t>(
        nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(flags));
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
    if (!parser->parseFromFile(onnx_path.c_str(),
                               static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
      for (int i = 0; i < parser->getNbErrors(); ++i)
        std::cerr << parser->getError(i)->desc() << "\n";
      throw std::runtime_error("ONNX parse failed");
    }

    std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, workspace_mb << 20);
    if (fp16) {
      if (!builder->platformHasFastFp16()) throw std::runtime_error("FP16 not supported");
      config->setFlag(nvinfer1::BuilderFlag::kFP16);
    }

    std::cerr << "building " << onnx_path << " (" << (fp16 ? "fp16" : "fp32")
              << ", workspace " << workspace_mb << " MB) ...\n";
    auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<nvinfer1::IHostMemory> plan(
        builder->buildSerializedNetwork(*network, *config));
    if (!plan) throw std::runtime_error("buildSerializedNetwork failed");
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::ofstream f(out_path, std::ios::binary);
    f.write(static_cast<const char*>(plan->data()), plan->size());
    if (!f) throw std::runtime_error("cannot write " + out_path);
    std::cout << "saved " << out_path << "  size=" << (plan->size() >> 20)
              << " MiB  build=" << sec << " s\n";
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
