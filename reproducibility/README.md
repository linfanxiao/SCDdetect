# SCDdetect analysis code

Python analysis and figure-generation scripts for the hydroxyurea response
study in Angolan children with sickle cell anemia.

Software versions are in `environment.json`. Install the pinned Python
dependencies with `python -m pip install -r requirements.txt`.

The accompanying journal Supplementary Code archive supplies the aggregate
association summaries, figure templates and other reference inputs used by
the scripts. Use the accompanying archive as the working directory for the
aggregate checks below. It also describes which inputs require controlled
access for a full reproduction.

```sh
python -X utf8 verify_initial_hu_screen.py
python -X utf8 test_reproduction.py
python -X utf8 run_reproduction.py --data-dir STUDY_DATA --results-dir STUDY_RESULTS --figures-dir FIGURE_OUTPUT
```

Request controlled inputs from the corresponding authors under the study's
data availability terms. Store derived participant-level output in the
controlled study environment. The Shiny application is maintained at the
root of this repository.
