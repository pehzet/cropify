# Cropify

Cropify is the experimental Streamlit application used in our explainable-AI study. It combines a neural-network crop recommendation model, global SHAP feature importance, an LLM-based decision assistant, and the study workflow for decisions, certainty ratings, and feedback.

## Study conditions

Participants were assigned to one of two conditions that share the same dashboard:

- **Treatment** (`GROUP = "treatment"`): the dashboard plus the *Cropify Decision Assistant*, a chat component powered by OpenAI `gpt-4o-mini` with tool access to statistics of the training data. Participants had to type at least 50 characters into the chat before they could submit a decision.
- **Control** (`GROUP = "control"`): the same dashboard without the assistant.

During the study, the two conditions ran as two separate deployments built from two branches of the development repository: `with-llm` (treatment) and `without-llm` (control). This repository merges both branches into one code base. A switch in the configuration selects the condition (see [Configuration](#configuration)).

Each session follows the same flow: the participant enters their Prolific ID, completes one training decision (always test case 1), and then makes three main decisions on test cases drawn at random from cases 2 to 10. After each decision, the participant rates their certainty and sees the correct answer with a short explanation.

## Repository contents

- `app.py`: Streamlit entry point and study flow
- `study_config.py`: switch between the treatment and the control condition
- `chatbot.py`: OpenAI assistant and tool-call integration (treatment only)
- `instructions.txt`: system prompt of the assistant, as deployed in the study
- `function_config.json`: tool definitions available to the assistant
- `pages/`: user-interface components
- `prediction_model/`: model interface, training code, and global SHAP analysis
- `prediction_model/data/`: training data, test cases, and the reference table used by the app
- `prediction_model/model/nn_model.keras`: trained model used by the app
- `images/shap_global_bar.png`: global feature-importance chart shown in the app
- `lime_survey/`: questionnaire that framed the app (see [Survey](#survey))

Local session exports, credentials, caches, debug files, duplicated or unused generated artifacts, and superseded implementations are intentionally excluded.

## Dataset

The model and the decision tasks are based on the [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) by Atharva Ingle (Kaggle), which is licensed under the Apache License 2.0.

`prediction_model/data/Crop_recommendation.csv` is the adapted version used in the study. It contains 1,697 rows with 15 crop labels and seven features (N, P, K, temperature, humidity, pH, rainfall). Its set of crop labels and its number of rows differ from the original Kaggle release.

`prediction_model/data/test_cases.csv` holds one test case per crop: the data point closest to the mean feature values of its crop. Test case 1 (soybeans) served as the training decision.

## Setup

Python 3.10 to 3.12 is required (TensorFlow 2.18 provides no wheels for Python 3.13). The pinned versions in `requirements.txt` match the environment used during the study.

Clone the repository, change into the `Cropify` directory, and install the dependencies:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and adjust the values:

- `[study] GROUP`: `"treatment"` or `"control"`. If the setting is missing, the treatment condition is used.
- `[llm]`: OpenAI API key and model name. Required for the treatment condition only.
- `[image] img_url`: publicly reachable URL of `images/shap_global_bar.png`, for example its raw GitHub URL. The image is sent to the assistant.
- `[sciebo]`: optional WebDAV credentials for uploading session exports.

Each session is saved as `session_state_<Prolific ID>.json` in the working directory and, if configured, uploaded via WebDAV. Never commit `.streamlit/secrets.toml`.

## Run the application

From the repository root:

```bash
streamlit run app.py
```

To run both conditions side by side as in the study, deploy the app twice with different `GROUP` values.

## Reproduce derived artifacts

The repository includes helper scripts for regenerating derived data and explanations. Run them from the repository root:

```bash
python prediction_model/crop_optimal_values.py
python prediction_model/shap_global.py
```

`crop_optimal_values.py` regenerates the quartile table shown in the app exactly.

`shap_global.py` writes `shap_global_bar.png` and `shap_global_values.json` to the working directory. With its default settings, it uses all training samples as background and explains all test samples, so repeated runs give nearly identical values. These values differ from the chart used in the study, which was created in July 2025 with the same model and data split: a re-run with the pinned packages gives, for example, N ≈ 0.090 instead of 0.112, and humidity drops from second to fourth place. The chart in `images/shap_global_bar.png` and the values in `instructions.txt` are the ones participants and the assistant saw during the study.

The model training implementation is in `prediction_model/neural_network.py`. The application loads the included trained model automatically. A new model is only trained if the model file is missing or `FORCE_TRAIN` is set, and training is not seeded either.

## Notes on fidelity to the study

- The code was cleaned up for publication (formatting, removal of unused code, English comments). The behavior of both conditions is unchanged, with one exception: the control deployment still created an invisible assistant object, so its session exports contain an unused system prompt in `chat_history`. Here, the control condition creates no assistant and needs no OpenAI key.
- OpenAI has scheduled `gpt-4o-mini` for retirement (see the [OpenAI deprecations page](https://developers.openai.com/api/docs/deprecations)). Once it is no longer available, set `MODEL` to another model. The assistant's answers will then differ from those in the study.
- The following issues of the study deployment are intentionally kept:
  - `function_config.json` lists the crop label `grapges` instead of `grapes`. Tool calls with this label return an error.
  - In the treatment condition, submitting without a selected crop after reaching the 50-character threshold raises an error.
  - The model's prediction is not computed during the decision flow and was never shown to participants, so `predicted_labels` stays empty in the session exports.
  - The feedback page reads "Contragulations" for correct answers.

## Survey

`lime_survey/cropify_survey.lss` is the LimeSurvey export of the questionnaire around the app (consent, randomized group assignment, links to the app, and post-task scales). It can be imported into LimeSurvey. The following details were redacted for publication: the links to the two app deployments (replaced by `cropify-treatment.example.org` and `cropify-control.example.org`), the Prolific completion code, and the contact e-mail address.

## Citation

If you use Cropify, please cite it with the metadata in [`CITATION.cff`](CITATION.cff). GitHub offers this citation under "Cite this repository" on the repository page.

## License

Copyright 2024-2026 The Cropify authors.

This repository is licensed under the [Apache License 2.0](LICENSE). The license covers the code, the trained model, the survey export, and the data files. The data in `prediction_model/data/` is derived from the Crop Recommendation Dataset by Atharva Ingle, which is also licensed under the Apache License 2.0. See [`NOTICE`](NOTICE) for the attribution.
