library(vroom)
library(tidyverse)
library(tidymodels)
library(embed)
library(kknn)

train_data <- vroom("./GitHub/Stat348FP/train.csv") %>% 
  mutate(target = factor(target))
test_data <- vroom("./GitHub/Stat348FP/test.csv")

any(is.na(train_data))
any(is.na(test_data))

ggplot(data = train_data, aes(x = feat_5, y = target)) +
  geom_boxplot(outlier.shape = NA) +
  labs(title = "Example of Removed Feature", x = "Feature 5", y = "Categories to Predict")

Orecipe <- recipe(target ~ ., data = train_data) %>% 
  step_rm(c(id, feat_5, feat_6, feat_10, feat_21, feat_31, feat_47, feat_51,
            feat_52, feat_65, feat_77, feat_81, feat_84, feat_91, feat_93)) %>% 
  step_mutate_at(all_numeric_predictors() , fn = factor) %>% 
  step_other(all_factor_predictors(), threshold = .001) %>% 
  step_lencode_glm(all_factor_predictors(), outcome = vars(target)) 

prepped_recipe <- prep(Orecipe)
baked_data <- bake(prepped_recipe, new_data=train_data)
ncol(baked_data)

forest_mod <- rand_forest(mtry = tune(),
                          min_n=tune(),
                          trees=1000) %>%
  set_engine("ranger") %>%
  set_mode("classification")

knn_mod <- nearest_neighbor(neighbors=tune()) %>% # tune
  set_mode("classification") %>%
  set_engine("kknn")


forest_workflow <- workflow() %>% 
  add_recipe(Orecipe) %>%
  add_model(forest_mod) %>% 
  fit(data=train_data)

knn_workflow <- workflow() %>% 
  add_recipe(Orecipe) %>%
  add_model(knn_mod) 



tuning_grid <- grid_regular(mtry(range(c(1,15))),
                            min_n(),
                            levels = 5) ## L^2 total tuning possibilities

tuning_gridK <- grid_regular(neighbors(),
                            levels = 5)

folds <- vfold_cv(train_data, v = 5, repeats=1)

CV_results <- forest_workflow %>%
    tune_grid(
      resamples = folds,
      grid = tuning_grid,
      metrics = metric_set(roc_auc))

CV_resultsK <- knn_workflow %>%
  tune_grid(
    resamples = folds,
    grid = tuning_gridK,
    metrics = metric_set(roc_auc))

bestTune <- CV_results %>%
  select_best(metric = "roc_auc")

bestTuneK <- CV_resultsK %>% 
  select_best(metric = "roc_auc")

final_workflow <- forest_workflow %>%
  finalize_workflow(bestTune) %>% 
  fit(data=train_data)
  
final_workflowK <- knn_workflow %>%
  finalize_workflow(bestTuneK) %>% 
  fit(data=train_data)

O_predictions <- predict(final_workflow,
                           new_data=test_data,
                           type="prob") # "class" or "prob"

O_predictionsK <- predict(final_workflowK,
                         new_data=test_data,
                         type="prob") # "class" or "prob"

kaggle_sub <- bind_cols(test_data$id, O_predictions) %>% 
  rename_with(~ gsub("^\\.pred_", "", .x)) %>% 
  rename(id = ...1)

vroom_write(kaggle_sub,
            file="GitHub/Stat348FP/RF3.csv", delim=",")

kaggle_subK <- bind_cols(test_data$id, O_predictionsK) %>% 
  rename_with(~ gsub("^\\.pred_", "", .x)) %>% 
  rename(id = ...1)

vroom_write(kaggle_subK,
            file="GitHub/Stat348FP/KNN.csv", delim=",")
