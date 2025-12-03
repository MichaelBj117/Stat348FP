library(vroom)
library(tidyverse)
library(tidymodels)
library(embed)

train_data <- vroom("./GitHub/Stat348FP/train.csv") %>% 
  mutate(target = factor(target))
test_data <- vroom("./GitHub/Stat348FP/test.csv")





Orecipe <- recipe(target ~ ., data = train_data) %>% 
  step_rm(c(id, feat_5, feat_6, feat_10, feat_21, feat_31, feat_47, feat_51,
            feat_52, feat_65, feat_77, feat_81, feat_84, feat_91, feat_93)) %>% 
  step_mutate_at(all_numeric_predictors() , fn = factor) %>% 
  step_other(all_factor_predictors(), threshold = .001) %>% 
  step_dummy(all_predictors()) %>% 
  step_normalize(all_predictors()) %>%
  step_pca(all_predictors(), threshold=0.8)

prepped_recipe <- prep(Orecipe)
baked_data <- bake(prepped_recipe, new_data=train_data)
ncol(baked_data)

forest_mod <- rand_forest(mtry = tune(),
                          min_n=tune(),
                          trees=500) %>%
  set_engine("ranger") %>%
  set_mode("classification")

forest_workflow <- workflow() %>% 
  add_recipe(Orecipe) %>%
  add_model(forest_mod) 

tuning_grid <- grid_regular(mtry(range(c(1,10))),
                            min_n(),
                            levels = 5) ## L^2 total tuning possibilities

folds <- vfold_cv(train_data, v = 5, repeats=1)

CV_results <- forest_workflow %>%
  tune_grid(resamples=folds,
            grid=tuning_grid,
            metrics=metric_set(roc_auc)) #Or leave metrics NULL

bestTune <- CV_results %>%
  select_best(metric = "roc_auc")

final_workflow <- forest_workflow %>%
  finalize_workflow(bestTune) %>%
  fit(data=train_data)

O_predictions <- predict(final_workflow,
                           new_data=test_data,
                           type="class") # "class" or "prob"

kaggle_sub <- bind_cols(test_data$id, GGG_predictions[1]) %>% 
  rename(type = .pred_class) %>% 
  rename(id = ...1)

vroom_write(kaggle_sub,
            file="GitHub/GGG/SVML3.csv", delim=",")
