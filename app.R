library(shiny)
library(ggplot2)

# Load locked Ridge (lambda = 2.0) model parameters & smooth KDE reference curves
# (Zero individual-level patient data; synced 100% with the JGG manuscript)
params <- jsonlite::fromJSON("model_params.json", simplifyVector = TRUE)

predict_ridge <- function(model_obj, x_vec) {
  z_vec <- (x_vec - model_obj$mean) / model_obj$sd
  lin_pred <- model_obj$intercept + sum(model_obj$coef * z_vec)
  1.0 / (1.0 + exp(-max(min(lin_pred, 30), -30)))
}

snp_inputs_ui <- function() {
  tagList(
    tags$h5("7-Variant Candidate Panel (Effect Allele Dosage: 0 / 1 / 2)"),
    radioButtons("rs921067336", "rs921067336 (BCL11A, effect allele T):",
                 choices = c("TA/TA" = 0, "TA/T" = 1, "T/T" = 2), selected = 0, inline = TRUE),
    radioButtons("rs10209114", "rs10209114 (ETAA1, effect allele T):",
                 choices = c("C/C" = 0, "C/T" = 1, "T/T" = 2), selected = 0, inline = TRUE),
    radioButtons("rs13109747", "rs13109747 (DCHS2, effect allele T):",
                 choices = c("C/C" = 0, "C/T" = 1, "T/T" = 2), selected = 1, inline = TRUE),
    radioButtons("rs10017772", "rs10017772 (DCHS2, effect allele C):",
                 choices = c("T/T" = 0, "T/C" = 1, "C/C" = 2), selected = 1, inline = TRUE),
    radioButtons("rs11754021", "rs11754021 (HBS1L, effect allele G):",
                 choices = c("A/A" = 0, "A/G" = 1, "G/G" = 2), selected = 0, inline = TRUE),
    radioButtons("rs16966563", "rs16966563 (NOS2, effect allele C):",
                 choices = c("T/T" = 0, "T/C" = 1, "C/C" = 2), selected = 1, inline = TRUE),
    radioButtons("rs34198557", "rs34198557 (EML1, effect allele T):",
                 choices = c("C/C" = 0, "C/T" = 1, "T/T" = 2), selected = 0, inline = TRUE)
  )
}

dclin_inputs_ui <- function() {
  tagList(
    tags$h5("12-Month Hematologic Changes (Post-HU minus Pre-HU)"),
    numericInput("dHb", "\u0394Hb (g/dL):", value = 0.50, step = 0.1),
    numericInput("dMCV", "\u0394MCV (fL):", value = 8.0, step = 0.5),
    numericInput("dMCH", "\u0394MCH (pg):", value = 3.5, step = 0.2),
    numericInput("dWBC", "\u0394WBC (10\u2079/L):", value = -2.0, step = 0.5),
    numericInput("dRETIC", "\u0394Reticulocytes (%):", value = -3.0, step = 0.5)
  )
}

ui <- fluidPage(
  tags$head(
    tags$style(HTML("
      body { font-family: 'Helvetica Neue', Arial, sans-serif; color: #1E293B; background-color: #FFFFFF; }
      .disclaimer-box { background-color: #F8FAFC; border-left: 4px solid #3B7EA1; padding: 10px 14px; margin-bottom: 16px; font-size: 13px; color: #334155; }
      .result-card { background-color: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 6px; padding: 14px 18px; margin-bottom: 16px; }
    "))
  ),
  titlePanel("SCDdetect: Hydroxyurea HbF Response Classifier"),
  div(class = "disclaimer-box",
      tags$strong("Research Use Only: "),
      "Implements L2-penalized (Ridge, \u03bb = 2.0) logistic regression models from the Angolan pediatric sickle cell anemia cohort (N = 125; Luanda n = 98, Bengo n = 27). ",
      "Responders are defined by follow-up HbF > 20% or \u0394HbF \u2265 5 percentage points. ",
      "Candidate genetic variants were prioritized within this cohort; models are not externally validated for independent clinical decision-making."
  ),
  sidebarLayout(
    sidebarPanel(
      width = 4,
      selectInput(
        "model_key", "Select Model:",
        choices = c(
          "On-treatment: 7-variant + \u0394 Clinical (AUC 0.867)" = "on_snp7_dclin5",
          "Pre-treatment: Baseline + 7-variant (AUC 0.803)"    = "pre_base_snp7",
          "On-treatment: \u0394 Clinical only (AUC 0.739)"      = "on_dclin5"
        ),
        selected = "on_snp7_dclin5"
      ),
      tags$hr(),
      uiOutput("dynamic_inputs"),
      tags$br(),
      actionButton("predict_btn", "Calculate Response Probability", class = "btn-primary", width = "100%")
    ),
    mainPanel(
      width = 8,
      uiOutput("result_summary_box"),
      plotOutput("density_plot", height = "380px"),
      tags$hr(),
      tags$p(style = "font-size: 12px; color: #64748B;",
             "Note: Reference distributions display smoothed out-of-fold cohort densities only; no individual-level patient records are stored in this application.")
    )
  )
)

server <- function(input, output, session) {
  output$dynamic_inputs <- renderUI({
    req(input$model_key)
    if (input$model_key == "pre_base_snp7") {
      tagList(
        tags$h5("Baseline Pre-Treatment Covariates"),
        numericInput("PreHU_HbF", "Pre-HU HbF (%):", value = 6.5, min = 0, max = 50, step = 0.5),
        selectInput("Male", "Sex:", choices = c("Female" = 0, "Male" = 1), selected = 0),
        numericInput("Age1st_months", "Age at first manifestation (months):", value = 12, min = 0, max = 240, step = 1),
        tags$hr(),
        snp_inputs_ui()
      )
    } else if (input$model_key == "on_dclin5") {
      dclin_inputs_ui()
    } else {
      tagList(
        dclin_inputs_ui(),
        tags$hr(),
        snp_inputs_ui()
      )
    }
  })

  calc_result <- eventReactive(input$predict_btn, {
    m <- params$models[[input$model_key]]
    if (input$model_key == "pre_base_snp7") {
      x <- c(
        as.numeric(input$PreHU_HbF),
        as.numeric(input$Male),
        as.numeric(input$Age1st_months),
        as.numeric(input$rs921067336), as.numeric(input$rs10209114),
        as.numeric(input$rs13109747),  as.numeric(input$rs10017772),
        as.numeric(input$rs11754021),  as.numeric(input$rs16966563),
        as.numeric(input$rs34198557)
      )
    } else if (input$model_key == "on_dclin5") {
      x <- c(
        as.numeric(input$dHb), as.numeric(input$dMCV), as.numeric(input$dMCH),
        as.numeric(input$dWBC), as.numeric(input$dRETIC)
      )
    } else {
      x <- c(
        as.numeric(input$rs921067336), as.numeric(input$rs10209114),
        as.numeric(input$rs13109747),  as.numeric(input$rs10017772),
        as.numeric(input$rs11754021),  as.numeric(input$rs16966563),
        as.numeric(input$rs34198557),
        as.numeric(input$dHb), as.numeric(input$dMCV), as.numeric(input$dMCH),
        as.numeric(input$dWBC), as.numeric(input$dRETIC)
      )
    }
    shiny::validate(shiny::need(
      length(x) == length(m$mean) && all(is.finite(x)),
      "Please enter valid numeric values for all fields."
    ))
    prob <- predict_ridge(m, x)
    list(prob = prob, model = m)
  })

  output$result_summary_box <- renderUI({
    res <- calc_result()
    pct <- sprintf("%.1f%%", res$prob * 100)
    cls <- ifelse(res$prob >= 0.5, "Predicted HbF Responder", "Predicted Non-/Poor Responder")
    div(class = "result-card",
        tags$h4(res$model$label, style = "margin-top: 0; color: #0F172A;"),
        tags$p(style = "font-size: 18px; margin-bottom: 6px;",
               tags$strong("Estimated Responder Probability: "), tags$span(style = "color: #3B7EA1; font-weight: bold;", pct),
               "  (", cls, ")"),
        tags$p(style = "font-size: 13px; color: #475569; margin-bottom: 0;",
               sprintf("Reference cohort performance: Repeated 10\u00d75-fold CV AUC = %.3f | Bengo site-split AUC = %.3f | Ridge \u03bb = 2.0",
                       res$model$cv_auc, res$model$bengo_auc))
    )
  })

  output$density_plot <- renderPlot({
    res <- calc_result()
    rd <- res$model$reference_density
    df_plot <- rbind(
      data.frame(Probability = rd$grid_x, Density = rd$density_responder, Group = "Responders (n = 75)"),
      data.frame(Probability = rd$grid_x, Density = rd$density_nonresponder, Group = "Non-/Poor responders (n = 50)")
    )
    ggplot(df_plot, aes(x = Probability, y = Density, fill = Group, color = Group)) +
      geom_area(alpha = 0.30, position = "identity", linewidth = 0.9) +
      geom_vline(xintercept = res$prob, color = "#D66A5A", linewidth = 1.2, linetype = "dashed") +
      annotate("label", x = min(max(res$prob, 0.14), 0.86), y = max(df_plot$Density) * 0.95,
               label = sprintf("Entered profile: %.1f%%", res$prob * 100),
               fill = "white", color = "#D66A5A", fontface = "bold", size = 4) +
      scale_fill_manual(values = c("Responders (n = 75)" = "#3B7EA1", "Non-/Poor responders (n = 50)" = "#D9A74A")) +
      scale_color_manual(values = c("Responders (n = 75)" = "#3B7EA1", "Non-/Poor responders (n = 50)" = "#D9A74A")) +
      scale_x_continuous(limits = c(0, 1), labels = function(x) paste0(round(x * 100), "%")) +
      labs(
        title = "Entered Profile Relative to Cohort Out-of-Fold Probability Distributions",
        x = "Estimated Probability of HbF Response",
        y = "Smoothed Density",
        fill = NULL, color = NULL
      ) +
      theme_minimal(base_size = 13) +
      theme(
        legend.position = "top",
        plot.title = element_text(hjust = 0.5, face = "bold", size = 13, color = "#0F172A"),
        panel.grid.minor = element_blank()
      )
  })
}

shinyApp(ui = ui, server = server)
