"""One private job. Only for a disposable worker without network or host mounts."""
import hashlib
import json
import os
import sys
from pathlib import Path


def main():
    if (sys.platform != "linux" or os.getuid() != 65534 or not Path("/.dockerenv").exists()
            or os.access("/grader", os.W_OK) or os.listdir("/sys/class/net") != ["lo"]):
        raise SystemExit("Requires the isolated scoring image")
    from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
    from lcb_runner.evaluation import codegen_metrics, extract_instance_results
    data = json.load(sys.stdin)
    key = data["key"]
    if (key["grader"] != "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
            or key["code_sha256"] != hashlib.sha256(data["code"].encode()).hexdigest()
            or key["item"] != str(data["problem"]["question_id"])):
        raise ValueError("Mismatched job")
    problem = CodeGenerationProblem(**data["problem"])
    sample = problem.get_evaluation_sample()
    if not json.loads(sample["input_output"])["inputs"]:
        raise ValueError("No test inputs")
    _, results, metadata = codegen_metrics([sample], [[data["code"]]], k_list=[1],
                                            num_process_evaluate=1, timeout=10)
    if json.loads(metadata[0][0]).get("error_code") == -5 or not results[0][0]:
        raise RuntimeError("Grader did not finish")
    passed = extract_instance_results(results)[0][0]
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    print("RESULT", digest, int(passed), flush=True)


if __name__ == "__main__":
    main()
