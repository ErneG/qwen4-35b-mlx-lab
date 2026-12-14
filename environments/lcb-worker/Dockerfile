FROM python:3.12-slim-bookworm
ENV OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HOME=/tmp
RUN python -m pip install --only-binary=:all: --no-cache-dir datasets==3.6.0 numpy==2.2.6 tqdm==4.67.1 sortedcontainers==2.4.0
WORKDIR /grader
COPY lcb_runner /grader/lcb_runner
COPY grade.py LICENSE /grader/
# The host files are private. Set permissions only in the image.
RUN chmod -R a=rX /grader
USER 65534:65534
RUN --network=none python -B -c "import os, grade; from lcb_runner.benchmarks.code_generation import CodeGenerationProblem; from lcb_runner.evaluation import codegen_metrics, extract_instance_results; assert os.getuid()==65534 and not os.access('/grader/grade.py', os.W_OK)"
ENTRYPOINT ["python","-B","/grader/grade.py"]
