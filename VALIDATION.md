# How the course is tested

The most recent course-wide wording update passed all 97 automated tests. All 9 student notebooks and all 9 instructor notebooks also ran on a CPU. The student notebooks showed feedback for blank answers without crashing. Every instructor answer passed its grader.

To repeat the checks, install the dependencies listed in the README, then run:

```bash
python -m pytest -q
python -m scripts.run_all --folder both --in-process
```

The notebook runner uses the local grading package and skips the Colab install command. The `--in-process` option runs the cells through IPython. GitHub Actions runs them in separate Jupyter kernels. These checks do not measure Colab setup time or promise a particular Colab runtime.
