autodl-container-09cf479e30-b481c112# python code/train_single_qa.py
[Args] Namespace(learning_rate=2e-05, weight_decay=0.01, num_train_epochs=7, grad_accum=8, output_dir='/root/autodl-tmp/finetuned_single_qa')
✓ WandB online
✓ Loaded train(merge)=15158, val(EWT dev)=2001, test(EWT test)=2077
✓ Using local model from: /NLP_Research/model_weights/DeepSeek-R1-Distill-Qwen-1.5B
`torch_dtype` is deprecated! Use `dtype` instead!
✓ Gradient checkpointing enabled
✓ Encoded split=train, size=15158
✓ Encoded split=validation, size=2001
✓ Encoded split=test, size=2077
/NLP_Research/code/train_single_qa.py:278: FutureWarning: `tokenizer` is deprecated and will be removed in version 5.0.0 for `AnswerOnlyLossTrainer.__init__`. Use `processing_class` instead.
  trainer = AnswerOnlyLossTrainer(
The tokenizer has new PAD/BOS/EOS tokens that differ from the model config and generation config. The model config and generation config were aligned accordingly, being updated with the tokenizer's values. Updated tokens: {'bos_token_id': 151646, 'pad_token_id': 151643}.
Gradient accumulation steps mismatch: GradientAccumulationPlugin has 1, DeepSpeed config has 8. Using DeepSpeed's value.
[rank0]:W1122 19:22:47.714000 5518 site-packages/torch/utils/cpp_extension.py:2425] TORCH_CUDA_ARCH_LIST is not set, all archs for visible cards are included for compilation. 
[rank0]:W1122 19:22:47.714000 5518 site-packages/torch/utils/cpp_extension.py:2425] If this is not desired, please set os.environ['TORCH_CUDA_ARCH_LIST'] to specific architectures.
  1%|▏                      | 7/833 [00:53<1:39:56,  7.26s/it]^C[rank0]: Traceback (most recent call last):
[rank0]:   File "/NLP_Research/code/train_single_qa.py", line 304, in <module>
[rank0]:     main()
[rank0]:   File "/NLP_Research/code/train_single_qa.py", line 290, in main
[rank0]:     trainer.train()
[rank0]:   File "/root/miniconda3/lib/python3.12/site-packages/transformers/trainer.py", line 2325, in train
[rank0]:     return inner_training_loop(
[rank0]:            ^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/root/miniconda3/lib/python3.12/site-packages/transformers/trainer.py", line 2674, in _inner_training_loop
[rank0]:     tr_loss_step = self.training_step(model, inputs, num_items_in_batch)
[rank0]:                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/root/miniconda3/lib/python3.12/site-packages/transformers/trainer.py", line 4071, in training_step
[rank0]:     self.accelerator.backward(loss, **kwargs)
[rank0]:   File "/root/miniconda3/lib/python3.12/site-packages/accelerate/accelerator.py", line 2732, in backward
[rank0]:     self.deepspeed_engine_wrapped.backward(loss, sync_gradients=self.sync_gradients, **kwargs)
[rank0]:   File "/root/miniconda3/lib/python3.12/site-packages/accelerate/utils/deepspeed.py", line 270, in backward
[rank0]:     self.engine.backward(loss, **kwargs)
[rank0]:   File "/root/miniconda3/lib/python3.12/site-packages/deepspeed/utils/nvtx.py", line 20, in wrapped_fn
[rank0]:     ret_val = func(*args, **kwargs)
[rank0]:               ^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/root/miniconda3/lib/python3.12/site-packages/deepspeed/runtime/engine.py", line 2356, in backward
[rank0]:     self._do_optimizer_backward(loss, retain_graph)
[rank0]:   File "/root/miniconda3/lib/python3.12/site-packages/deepspeed/runtime/engine.py", line 2297, in _do_optimizer_backward
[rank0]:     self.optimizer.backward(loss, retain_graph=retain_graph)
[rank0]:   File "/root/miniconda3/lib/python3.12/site-packages/deepspeed/runtime/zero/stage_1_and_2.py", line 2245, in backward
[rank0]:     self.loss_scaler.backward(loss.float(), retain_graph=retain_graph)
[rank0]:   File "/root/miniconda3/lib/python3.12/site-packages/deepspeed/runtime/fp16/loss_scaler.py", line 65, in backward
[rank0]:     scaled_loss.backward(retain_graph=retain_graph)
[rank0]:   File "/root/miniconda3/lib/python3.12/site-packages/torch/_tensor.py", line 647, in backward
[rank0]:     torch.autograd.backward(
[rank0]:   File "/root/miniconda3/lib/python3.12/site-packages/torch/autograd/__init__.py", line 354, in backward
[rank0]:     _engine_run_backward(
[rank0]:   File "/root/miniconda3/lib/python3.12/site-packages/torch/autograd/graph.py", line 829, in _engine_run_backward
[rank0]:     return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]: KeyboardInterrupt
^[[A^[[A^C^CException ignored in atexit callback: <function _start_and_connect_service.<locals>.teardown_atexit at 0x7f341c308900>
Traceback (most recent call last):
  File "/root/miniconda3/lib/python3.12/site-packages/wandb/sdk/lib/service/service_connection.py", line 61, in teardown_atexit
socket.send() raised exception.
socket.send() raised exception.
    conn.teardown(hooks.exit_code)
  File "/root/miniconda3/lib/python3.12/site-packages/wandb/sdk/lib/service/service_connection.py", line 238, in teardown
    return self._proc.join()
           ^^^^^^^^^^^^^^^^^
  File "/root/miniconda3/lib/python3.12/site-packages/wandb/sdk/lib/service/service_process.py", line 57, in join
    return self._process.wait()
           ^^^^^^^^^^^^^^^^^^^^
  File "/root/miniconda3/lib/python3.12/subprocess.py", line 1277, in wait
    self._wait(timeout=sigint_timeout)
  File "/root/miniconda3/lib/python3.12/subprocess.py", line 2047, in _wait
    time.sleep(delay)
KeyboardInterrupt: 
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
socket.send() raised exception.
[rank0]:[W1122 19:24:02.059300989 ProcessGroupNCCL.cpp:1538] Warning: WARNING: destroy_process_group() was not called before program exit, which can leak resources. For more info, please see https://pytorch.org/docs/stable/distributed.html#shutdown (function operator())
^C^C^C^C^C^C^C^C
autodl-container-09cf479e30-b481c112# python code/train_single_qa.py
[Args] Namespace(learning_rate=2e-05, weight_decay=0.01, num_train_epochs=7, grad_accum=8, output_dir='/root/autodl-tmp/finetuned_single_qa')
✓ WandB online
✓ Loaded train(merge)=15158, val(EWT dev)=2001, test(EWT test)=2077
✓ Using local model from: /NLP_Research/model_weights/DeepSeek-R1-Distill-Qwen-1.5B
`torch_dtype` is deprecated! Use `dtype` instead!
✓ Gradient checkpointing enabled
✓ Encoded split=train, size=15158
✓ Encoded split=validation, size=2001
✓ Encoded split=test, size=2077
/NLP_Research/code/train_single_qa.py:278: FutureWarning: `tokenizer` is deprecated and will be removed in version 5.0.0 for `AnswerOnlyLossTrainer.__init__`. Use `processing_class` instead.
  trainer = AnswerOnlyLossTrainer(
The tokenizer has new PAD/BOS/EOS tokens that differ from the model config and generation config. The model config and generation config were aligned accordingly, being updated with the tokenizer's values. Updated tokens: {'bos_token_id': 151646, 'pad_token_id': 151643}.
Gradient accumulation steps mismatch: GradientAccumulationPlugin has 1, DeepSpeed config has 8. Using DeepSpeed's value.
[rank0]:W1122 19:24:46.624000 8742 site-packages/torch/utils/cpp_extension.py:2425] TORCH_CUDA_ARCH_LIST is not set, all archs for visible cards are included for compilation. 
[rank0]:W1122 19:24:46.624000 8742 site-packages/torch/utils/cpp_extension.py:2425] If this is not desired, please set os.environ['TORCH_CUDA_ARCH_LIST'] to specific architectures.
{'loss': 0.7138, 'grad_norm': 1.1117984056472778, 'learning_rate': 1.8823529411764708e-05, 'epoch': 0.42}
{'loss': 0.2768, 'grad_norm': 1.4810093641281128, 'learning_rate': 1.7623049219687876e-05, 'epoch': 0.84}
{'eval_loss': 0.24548748135566711, 'eval_runtime': 22.4036, 'eval_samples_per_second': 89.316, 'eval_steps_per_second': 5.624, 'epoch': 1.0}
{'loss': 0.2008, 'grad_norm': 1.2327513694763184, 'learning_rate': 1.6422569027611048e-05, 'epoch': 1.26}                   
{'loss': 0.1548, 'grad_norm': 0.730516254901886, 'learning_rate': 1.5222088835534214e-05, 'epoch': 1.68}
{'eval_loss': 0.1767587512731552, 'eval_runtime': 22.4534, 'eval_samples_per_second': 89.118, 'eval_steps_per_second': 5.612, 'epoch': 2.0}
{'loss': 0.1363, 'grad_norm': 0.3471187949180603, 'learning_rate': 1.4021608643457386e-05, 'epoch': 2.1}                    
{'loss': 0.1049, 'grad_norm': 0.9754043221473694, 'learning_rate': 1.2821128451380554e-05, 'epoch': 2.52}
{'loss': 0.0975, 'grad_norm': 0.45928943157196045, 'learning_rate': 1.1620648259303722e-05, 'epoch': 2.95}
{'eval_loss': 0.1547781080007553, 'eval_runtime': 22.3551, 'eval_samples_per_second': 89.51, 'eval_steps_per_second': 5.636, 'epoch': 3.0}
{'loss': 0.0822, 'grad_norm': 0.26399219036102295, 'learning_rate': 1.0420168067226892e-05, 'epoch': 3.36}                  
{'loss': 0.0758, 'grad_norm': 0.8969401717185974, 'learning_rate': 9.21968787515006e-06, 'epoch': 3.78}
{'eval_loss': 0.14719684422016144, 'eval_runtime': 22.3938, 'eval_samples_per_second': 89.355, 'eval_steps_per_second': 5.627, 'epoch': 4.0}
{'loss': 0.0662, 'grad_norm': 0.5703992247581482, 'learning_rate': 8.01920768307323e-06, 'epoch': 4.2}                      
{'loss': 0.0534, 'grad_norm': 0.37353184819221497, 'learning_rate': 6.8187274909964e-06, 'epoch': 4.62}
{'eval_loss': 0.14628590643405914, 'eval_runtime': 22.4086, 'eval_samples_per_second': 89.296, 'eval_steps_per_second': 5.623, 'epoch': 5.0}
{'loss': 0.0563, 'grad_norm': 0.5747230648994446, 'learning_rate': 5.618247298919568e-06, 'epoch': 5.04}                    
{'loss': 0.0444, 'grad_norm': 0.6914302110671997, 'learning_rate': 4.417767106842738e-06, 'epoch': 5.46}
{'loss': 0.0411, 'grad_norm': 0.2829202711582184, 'learning_rate': 3.2172869147659065e-06, 'epoch': 5.89}
{'eval_loss': 0.1436833292245865, 'eval_runtime': 22.4019, 'eval_samples_per_second': 89.323, 'eval_steps_per_second': 5.625, 'epoch': 6.0}
{'loss': 0.0389, 'grad_norm': 0.4454723000526428, 'learning_rate': 2.0168067226890756e-06, 'epoch': 6.3}                    
{'loss': 0.0367, 'grad_norm': 0.8908159732818604, 'learning_rate': 8.163265306122449e-07, 'epoch': 6.73}
{'eval_loss': 0.14366072416305542, 'eval_runtime': 22.4201, 'eval_samples_per_second': 89.25, 'eval_steps_per_second': 5.62, 'epoch': 7.0}
{'train_runtime': 6330.0458, 'train_samples_per_second': 16.762, 'train_steps_per_second': 0.132, 'train_loss': 0.1321869425985421, 'epoch': 7.0}
100%|█████████████████████| 833/833 [1:45:30<00:00,  7.60s/it]
Evaluating on validation set...
100%|███████████████████████| 126/126 [00:22<00:00,  5.66it/s]
Validation metrics: {'eval_loss': 0.14366072416305542, 'eval_runtime': 22.2925, 'eval_samples_per_second': 89.761, 'eval_steps_per_second': 5.652, 'epoch': 7.0}
Evaluating on test set...