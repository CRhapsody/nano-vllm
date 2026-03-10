from transformers import AutoModelForCausalLM
import torch.nn as nn
# I want to model llama2 from scratch

@dataclass
class llam2Config:
    vocab_size = 32000
    hidden_size = 4096
    num_attention_heads = 32 # for q
    num_key_value_heads = 32 # for k and v,  = 1 means MQA, >1 & 32> means GQA, =32 means MHA
    num_intermediate_size = 11008 # TODO: what's that?
    num_layers = 32
    hidden_act = "silu" # for swiglu
    max_position_embeddings = 4096 # TODO: how to extend context length?
    initializer_range = 0.02
    rms_norm_eps = 1e-6
    use_cache = True # last key/value attentions means all history k/v attentions
    pad_token_id : int = None
    bos_token_id : int = 1
    eos_token_id : int = 2
    pretraining_tp = 1
    tie_word_embeddings = False


    







class Llama2Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        # input processing
        self.tokenizer = None # TODO: add tokenizer
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size)

        # Transformer backbone
        self.RMSNorm = nn.RMSNorm(config.hidden_size)
        self.rope = RotaryEmbedding(config.hidden_size, config.max_position_embeddings)
        self.attention = Attention(config.hidden_size, config.num_heads) # TODO: add attention
        self.swiglu = Swiglu(config.hidden_size)

        # output processing
        self.final_RMSNorm = nn.RMSNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)
    


    def _learning_test(self):
        from transformers import LlamaModel, LlamaConfig
        configuration = LlamaConfig()
        print(configuration)
        # model = LlamaModel(configuration)

    
    



    
        


