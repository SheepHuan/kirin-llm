
from transformers.models.qwen2.modeling_qwen2  import (
    Qwen2Attention,
    Qwen2FlashAttention2,
    Qwen2SdpaAttention,
    Qwen2DecoderLayer,
    Qwen2Model,
    Qwen2ForCausalLM,
)
from custom_op import apply_custom_rotary_pos_emb,add_softmax,rms_norm
import torch
from typing import Optional, Tuple, List
from transformers.cache_utils import Cache
import torch.nn as nn
import math
import os
import onnx
from transformers.modeling_outputs import BaseModelOutputWithPast,CausalLMOutputWithPast

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def patch_attention_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        # Extract cos and sin from kwargs first
        cos = kwargs.get('cos', None)
        sin = kwargs.get('sin', None)

        # If not in kwargs, try rope_cos and rope_sin
        if cos is None:
            cos = kwargs.get('rope_cos', None)
        if sin is None:
            sin = kwargs.get('rope_sin', None)

        if cos is None or sin is None:
            raise ValueError("cos and sin must be provided for RoPE.")

        # print("Patched Qwen2Attention forward called.")
        bsz, q_len, _ = hidden_states.size()
        # TODO: 转换参数类型

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)

        # Use provided cos/sin if available, otherwise compute from rotary_emb
        # if cos is None or sin is None:
        #     cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)

        query_states, key_states = apply_custom_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}  # Specific to RoPE models
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)


        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        attn_weights = add_softmax(attn_weights, attention_mask)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        return attn_output, None, None

def patch_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Tuple[torch.Tensor]] = None,
    output_attentions: Optional[bool] = False,
    use_cache: Optional[bool] = False,
    **kwargs,
) :
    residual = hidden_states

    # hidden_states = self.input_layernorm(hidden_states)
    hidden_states = rms_norm(hidden_states, self.input_layernorm.weight, self.input_layernorm.variance_epsilon)

    # Self Attention
    rope_cos = kwargs.get('rope_cos', None)
    rope_sin = kwargs.get('rope_sin', None)
    # Pass RoPE parameters through kwargs
    attn_kwargs = {}
    if rope_cos is not None and rope_sin is not None:
        attn_kwargs = {'cos': rope_cos, 'sin': rope_sin}

    hidden_states, self_attn_weights, present_key_value = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_value=past_key_value,
        output_attentions=output_attentions,
        use_cache=use_cache,
        **attn_kwargs
    )
    hidden_states = residual + hidden_states

    # Fully Connected
    residual = hidden_states
    # hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = rms_norm(hidden_states, self.post_attention_layernorm.weight, self.post_attention_layernorm.variance_epsilon)
    hidden_states = self.mlp(hidden_states)
    hidden_states = residual + hidden_states

    outputs = (hidden_states,)

    if output_attentions:
        outputs += (self_attn_weights,)

    if use_cache:
        outputs += (present_key_value,)

    return outputs

def patch_model_forward(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[List[torch.FloatTensor]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    **kwargs
):
    # Extract optional RoPE parameters from kwargs
    rope_cos = kwargs.get('rope_cos', None)
    rope_sin = kwargs.get('rope_sin', None)

    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    use_cache = use_cache if use_cache is not None else self.config.use_cache

    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    # retrieve input_ids and inputs_embeds
    if input_ids is not None and inputs_embeds is not None:
        raise ValueError("You cannot specify both decoder_input_ids and decoder_inputs_embeds at the same time")
    elif input_ids is not None:
        # batch_size, seq_length = input_ids.shape  # Unused variables
        pass
    elif inputs_embeds is not None:
        # batch_size, seq_length, _ = inputs_embeds.shape  # Unused variables
        pass
    else:
        raise ValueError("You have to specify either decoder_input_ids or decoder_inputs_embeds")

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    hidden_states = inputs_embeds

    # decoder layers
    all_hidden_states = () if output_hidden_states else None
    all_self_attns = () if output_attentions else None
    next_decoder_cache = None

    for decoder_layer in self.layers:
        # if output_hidden_states:
        #     all_hidden_states += (hidden_states,)

        if self.gradient_checkpointing and self.training:
            layer_outputs = self._gradient_checkpointing_func(
                decoder_layer.__call__,
                hidden_states,
                attention_mask,
                position_ids,
                past_key_values,
                output_attentions,
                use_cache,
            )
        else:
            # Pass RoPE parameters to attention layers via kwargs
            layer_kwargs = {}
            if rope_cos is not None and rope_sin is not None:
                layer_kwargs = {'rope_cos': rope_cos, 'rope_sin': rope_sin}

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                **layer_kwargs
            )

        hidden_states = layer_outputs[0]

        if use_cache:
            next_decoder_cache = layer_outputs[2 if output_attentions else 1]

    hidden_states = self.norm(hidden_states)

    if not return_dict:
        return tuple(v for v in [hidden_states, None, all_hidden_states, all_self_attns] if v is not None)
    return BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=None,
        hidden_states=None,
        attentions=None,
    )

def patch_casual_model_forward(
    self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs
):
    # Extract optional RoPE parameters from kwargs
    rope_cos = kwargs.get('rope_cos', None)
    rope_sin = kwargs.get('rope_sin', None)

    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    # For ONNX export, we primarily use inputs_embeds
    # Generate position_ids from inputs_embeds if not provided
    # if position_ids is None and inputs_embeds is not None:
    #     batch_size, seq_len, _ = inputs_embeds.shape
    #     position_ids = torch.arange(seq_len, dtype=torch.long, device=inputs_embeds.device).unsqueeze(0).expand(batch_size, -1)

    # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=return_dict,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
    )

    hidden_states = outputs[0]
    logits = self.lm_head(hidden_states)
    logits = logits.float()

    # loss = None
    # if labels is not None:
    #     # Shift so that tokens < n predict n
    #     shift_logits = logits[..., :-1, :].contiguous()
    #     shift_labels = labels[..., 1:].contiguous()
    #     # Flatten the tokens
    #     loss_fct = CrossEntropyLoss()
    #     shift_logits = shift_logits.view(-1, self.config.vocab_size)
    #     shift_labels = shift_labels.view(-1)
    #     # Enable model parallelism
    #     shift_labels = shift_labels.to(shift_logits.device)
    #     loss = loss_fct(shift_logits, shift_labels)

    loss = None  # Define loss variable

    if not return_dict:
        output = (logits,) + outputs[1:]
        return (loss,) + output if loss is not None else output

    return CausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
    )

def onnx_causal_model_forward(self, input_embeddings, attention_mask, rope_cos, rope_sin):
    """Simplified ONNX forward function with only 4 inputs"""
    return patch_casual_model_forward(
        self,
        input_ids=None,
        attention_mask=attention_mask,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=input_embeddings,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        rope_cos=rope_cos,
        rope_sin=rope_sin
    )

# Apply patches
Qwen2Attention.forward = patch_attention_forward
Qwen2FlashAttention2.forward = patch_attention_forward
Qwen2SdpaAttention.forward = patch_attention_forward
Qwen2DecoderLayer.forward = patch_decoder_layer_forward
Qwen2Model.forward = patch_model_forward
Qwen2ForCausalLM.forward = patch_casual_model_forward

def export_to_onnx(model, input_embeddings, attention_mask, rope_cos, rope_sin, save_path, verbose=False):
    """Export model to ONNX with optimized two-file output"""

    # Ensure model is in eval mode
    model.eval()

    # Create output directory
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Generate base name for external data
    base_name = os.path.splitext(os.path.basename(save_path))[0]
    external_data_path = os.path.join(os.path.dirname(save_path), f"{base_name}.data")

    # Remove existing files
    for file_path in [save_path, external_data_path]:
        if os.path.exists(file_path):
            os.remove(file_path)

    try:
        # Temporarily replace forward with ONNX version for export
        original_forward = model.forward
        model.forward = onnx_causal_model_forward.__get__(model, type(model))

        # Export to ONNX with simplified 4-input interface
        torch.onnx.export(
            model,
            (input_embeddings, attention_mask, rope_cos, rope_sin),
            save_path,
            input_names=["input_embeddings", "attention_mask", "rope_cos", "rope_sin"],
            output_names=["logits"],
            keep_initializers_as_inputs=False,
            training=torch.onnx.TrainingMode.EVAL,
            opset_version=17,  # Changed to 17 as 18 is not supported
            do_constant_folding=True,
            export_params=True,
            verbose=verbose,
            custom_opsets={"custom_cann": 17},  # Ensure custom ops are recognized
        )

        # Restore original forward
        model.forward = original_forward

        # Reload and save with external data configuration
        onnx_model = onnx.load(save_path, load_external_data=True)
        onnx.save(
            onnx_model,
            save_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=f"{base_name}.data",
            size_threshold=1024
        )

        # Verify output
        success = os.path.exists(save_path) and os.path.exists(external_data_path)

        if verbose or success:
            print(f"✅ ONNX export completed!")
            print(f"📄 {save_path}")
            print(f"📦 {external_data_path}")

            if success:
                onnx_size = os.path.getsize(save_path) / (1024*1024)
                data_size = os.path.getsize(external_data_path) / (1024*1024)
                print(f"ONNX file: {onnx_size:.2f} MB, Data file: {data_size:.2f} MB")

        return success

    except Exception as e:
        print(f"❌ Export failed: {str(e)}")
        return False


if __name__=="__main__":
    from transformers import Qwen2ForCausalLM

    # Configuration
    MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
    SEQ_LEN = 1024
    SAVE_PATH = "/root/code/kirin-llm/qwen2/onnx/qwen2-1_5b/qwen2-1.5b-instruct.onnx"

    print(f"Loading model: {MODEL_NAME}")
    model: Qwen2ForCausalLM = Qwen2ForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
        local_files_only=True
    )

    # Create sample inputs
    print("Creating sample inputs...")
    input_embeddings = torch.randn(1,SEQ_LEN, 1536, dtype=torch.float16).to("cuda")
    attention_mask = torch.zeros([1, 1, SEQ_LEN, SEQ_LEN], dtype=torch.float16).to("cuda")
    position_ids = torch.arange(SEQ_LEN, dtype=torch.long).unsqueeze(0).to("cuda")
    rope_cos, rope_sin = model.model.layers[0].self_attn.rotary_emb(position_ids, seq_len=position_ids.size(1))
    rope_cos = rope_cos.unsqueeze(0)
    rope_sin = rope_sin.unsqueeze(0)
    print("rope_cos shape:", rope_cos.shape)
    # Test model
    print("Testing model...")
    with torch.no_grad():
        output = model(inputs_embeds=input_embeddings, attention_mask=attention_mask,
                      position_ids=position_ids, rope_cos=rope_cos, rope_sin=rope_sin)
    # print(f"Output shape: {output.logits.shape}")

    # Export to ONNX
    print("Exporting to ONNX...")
    success = export_to_onnx(model, input_embeddings, attention_mask, rope_cos, rope_sin, SAVE_PATH, verbose=True)

    # if success:
    #     print("🎉 Export completed successfully!")
    # else:
    #     print("💥 Export failed!")
