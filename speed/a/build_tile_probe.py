"""Build private 32 and 64 row variants against the local Splash profiler."""
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1] / "b/upstream-splash"
out = root / "build/tile-probe"


def modify(source, old, new):
    contents = (root / source).read_text()
    if contents.count(old) != 1:
        raise ValueError(f"Unexpected Splash source {source}")
    (out / Path(source).name).write_text(contents.replace(old, new))


def compile_probe(*args):
    subprocess.run(["xcrun", "clang++", "-std=c++20", "-O3", "-Wall", "-Wextra", "-Werror",
                    "-Iruntime", "-Idev", "-mmacosx-version-min=26.4", *args], cwd=root, check=True)


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    modify("runtime/ops/KernelSelection.cpp", "  return config;\n}\n\n} // namespace splash::ops",
           """  if (step == StepKind::Prefill && !config.int8Passes && shape.sharedSlices <= 1 &&
      shape.experts == 256 && shape.expertsPerToken == 8 && rows == 2048)
    config.expertTile = MoeExpertTile::M64;
  return config;
}

} // namespace splash::ops""")
    modify("dev/benchmarks/decode_profile.mm", "      if (parityDirectory) {", r'''
      if (sweepDirectory) {
        auto &lane = lanes.front();
        std::filesystem::create_directories(*sweepDirectory);
        prefill(executor, lane, prompts.front(), answer);
        executor.end(lane.id);
        for (size_t i = 0; i < prompts.size(); ++i) {
          const auto &ids = prompts[i];
          const auto before = executor.telemetry().totalPrefillGpuSeconds;
          const auto start = std::chrono::steady_clock::now();
          prefill(executor, lane, ids, answer);
          const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
          const auto gpu = executor.telemetry().totalPrefillGpuSeconds - before;
          std::printf("cold %zu %zu %.9f %.9f\n", i, ids.size(), seconds, gpu);
          std::fflush(stdout);
          std::vector<uint32_t> tokens;
          while (!lane.finished)
            static_cast<void>(decodeCycle(backend, executor, std::span(&lane, 1), nullptr, &tokens));
          executor.end(lane.id);
          const auto prefix = *sweepDirectory / std::to_string(i);
          std::ofstream output(prefix.string()+".tokens", std::ios::binary);
          output.write(reinterpret_cast<const char *>(tokens.data()), tokens.size()*sizeof(uint32_t));
          model::RuntimeInstrumentation::captureTargetLogits(executor, true);
          if (!i) BackendInstrumentation::setDispatchProfiling(backend, true);
          prefill(executor, lane, ids, answer);
          if (!i) {
            BackendInstrumentation::setDispatchProfiling(backend, false);
            Table table;
            accumulate(table, BackendInstrumentation::takeDispatchProfile(backend));
            for (const auto &[name, value] : table)
              if (name.starts_with("moe_expert_gguf_m"))
                std::printf("expert %s %llu %.9f\n", name.c_str(),
                            static_cast<unsigned long long>(value.dispatches), value.gpuSeconds);
          }
          const auto logits = model::RuntimeInstrumentation::takeTargetLogits(executor);
          if (!output || logits.size() != 1 || logits[0].size() != descriptor.capabilities.vocabularySize)
            throw std::runtime_error("incomplete tile probe");
          std::ofstream file(prefix.string()+".logits", std::ios::binary);
          file.write(reinterpret_cast<const char *>(logits[0].data()), logits[0].size()*sizeof(float));
          if (!file) throw std::runtime_error("cannot save prefill logits");
          executor.end(lane.id);
          model::RuntimeInstrumentation::captureTargetLogits(executor, false);
        }
        return 0;
      }
      if (parityDirectory) {''')
    compile_probe("-c", out / "KernelSelection.cpp", "-o", out / "KernelSelection.o")
    compile_probe("-O2", "-fobjc-arc", "-c", out / "decode_profile.mm", "-o", out / "profile.o")
    for tile in (32, 64):
        objects = [out / "KernelSelection.o"] if tile == 64 else []
        compile_probe(out / "profile.o", *objects, "build/engine/metal/MetalBackendInstrumented.o",
                      "build/engine/model/RuntimeInstrumented.o", "build/engine/libsplash.a",
                      "-framework", "Foundation", "-framework", "Metal", "-framework", "IOKit",
                      "-framework", "IOSurface", "-o", out / f"tile{tile}")
