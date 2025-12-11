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
  step_lencode_glm(all_factor_predictors(), outcome = vars(target)) 

prepped_recipe <- prep(Orecipe)
baked_data_train <- bake(prepped_recipe, new_data=train_data)
baked_data_test<- bake(prepped_recipe, new_data=test_data)

vroom_write(x=baked_data_train, 
            file="GitHub/Stat348FP/train_od_for_dr.csv", delim=",")
vroom_write(x=baked_data_test,
            file="GitHub/Stat348FP/test_od_for_dr.csv", delim=",")

data_robot_pred <- vroom("C:/Users/mikey/Downloads/result-6934dfc039f764fe7653ee04.csv")
data_robot_pred_red <- data_robot_pred %>% 
  select(target_Class_1_PREDICTION, target_Class_2_PREDICTION, target_Class_3_PREDICTION,
         target_Class_4_PREDICTION, target_Class_5_PREDICTION, target_Class_6_PREDICTION,
         target_Class_7_PREDICTION, target_Class_8_PREDICTION, target_Class_9_PREDICTION) %>% 
  rename_with(
    ~ paste0("Class_", seq_along(.)),
    .cols = everything()
  )

dr_sub <- bind_cols(test_data$id, data_robot_pred_red) %>% 
  rename(id = ...1)  
vroom_write(dr_sub,
            file="GitHub/Stat348FP/DR.csv", delim=",")
