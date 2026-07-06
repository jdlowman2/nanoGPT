# python train.py config/train_shakespeare_char.py --device=cpu --compile=False --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
# train a miniature character-level shakespeare model
# good for debugging and playing on macbooks and such

out_dir = 'out-shakespeare-char'
eval_interval = 250 # keep frequent because we'll overfit
eval_iters = 20 # changed from 200
log_interval = 1 # don't print too too often. Changed from 10

# we expect to overfit on this small dataset, so only save when val improves
always_save_checkpoint = False

wandb_log = True # override via command line if you like
wandb_project = 'shakespeare-char'
wandb_run_name = 'mini-gpt'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 12 # changed from 64
block_size = 64 # context of up to 256 previous characters. Changed from 256

# baby GPT model :)
n_layer = 2 # changed from 6
n_head = 4 # changed from 6
n_embd = 128 # changed from 384
dropout = 0.0 # changed from 0.2

learning_rate = 1e-4 # with baby networks can afford to go a bit higher.
max_iters = 2000 # changed from 5000
lr_decay_iters = 2000 # make equal to max_iters usually. Changed from 5000
min_lr = 1e-4 # learning_rate / 10 usually
beta2 = 0.99 # make a bit bigger because number of tokens per iter is small

warmup_iters = 100 # not super necessary potentially

# on macbook also add
# device = 'cpu'  # run on cpu only
# compile = False # do not torch compile the model
device = "mps"      # Apple Silicon
compile = False