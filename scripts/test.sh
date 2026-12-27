python run.py \
  --eval_batch_size 8 \
  --data_path ./data/ASQP/rest15/v2/ \
  --task ASQP \
  --data_type rest15 \
  --model_path ../pretrained-models/SentiWSP \
  --checkpoint_path ./outputs/saves/ASQP/rest15/rest15_test_model.pkl \
  --do_test
