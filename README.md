# SCDdetect

SCDdetect demonstrates three ridge logistic regression models for fetal hemoglobin (HbF) response to hydroxyurea in an Angolan pediatric sickle cell anemia cohort. Enter an example profile to calculate the model output and view it alongside smoothed cohort reference distributions. The app is intended for research use and the models have no independent clinical validation.

| Model | Repeated cross-validation AUC | Luanda to Bengo site-split AUC |
| --- | ---: | ---: |
| Baseline covariates and seven variants | 0.803 | 0.794 |
| Five on-treatment hematologic changes | 0.739 | 0.841 |
| Seven variants and five on-treatment changes | 0.867 | 0.871 |

Candidate variants were prioritized using this cohort. These AUCs summarize the reported cohort analyses. App outputs use coefficients fitted to the full cohort. The repository contains R source, model coefficients, standardization parameters and smoothed densities.

## Run locally

```r
install.packages(c("shiny", "jsonlite", "ggplot2"))
shiny::runApp(".")
```

## Publish with GitHub Pages

Choose **GitHub Actions** under **Settings → Pages → Source**. The deployment workflow builds the browser-based Shiny app with Shinylive and publishes it when `main` is updated. It can also run from the **Actions** tab.

## Study analysis code

The manuscript analysis scripts, software versions and reproduction instructions are in [reproducibility](reproducibility/README.md).
