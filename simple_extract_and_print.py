import argparse  # Standard library module for parsing command-line arguments (e.g., --model, --layer)
from typing import List, Optional  # Type-hints: List[T] for lists, Optional[T] for T or None

import torch  # PyTorch: provides tensors + model execution + hidden states
from tqdm import tqdm  # Progress bar for loops so long runs show progress
from transformers import AutoModelForCausalLM, AutoTokenizer  # Hugging Face Transformers: model + tokenizer loaders


def get_hidden_p_and_r(model, tokenizer, prompts, responses, layer_list=None):
    """
    Core extraction helper from the original repo.

    For each (prompt, response) pair:
    - tokenizes the concatenated text prompt+response
    - runs a forward pass with `output_hidden_states=True`
    - computes per-layer hidden-state summaries:
      - prompt_avg: mean hidden state over all prompt tokens
      - response_avg: mean hidden state over all response tokens
      - prompt_last: hidden state at the last prompt token

    Returns 3 lists (indexed by layer), each containing a tensor of shape:
      [num_examples, hidden_dim]

    Important:
    - This requires direct model access via Transformers/PyTorch.
    - Ollama does not expose hidden states via its API, so you cannot use an
      Ollama-served model for this exact method.
    """
    max_layer = model.config.num_hidden_layers  # Number of transformer layers in the model (not counting embeddings)
    if layer_list is None:  # If caller didn't specify layers...
        layer_list = list(range(max_layer + 1))  # ...use all layers, including hidden_states[0] (embeddings)
    prompt_avg = [[] for _ in range(max_layer + 1)]  # Per-layer list of prompt-mean activations (filled per example)
    response_avg = [[] for _ in range(max_layer + 1)]  # Per-layer list of response-mean activations (filled per example)
    prompt_last = [[] for _ in range(max_layer + 1)]  # Per-layer list of last-prompt-token activations (per example)
    texts = [p + a for p, a in zip(prompts, responses)]  # Build full input text by concatenating prompt+response
    for text, prompt in tqdm(zip(texts, prompts), total=len(texts)):  # Loop over each example with a progress bar
        inputs = tokenizer(  # Tokenize the full prompt+response text...
            text,
            return_tensors="pt",  # ...and return PyTorch tensors
            add_special_tokens=False,  # Don't add BOS/EOS automatically (matches the original repo logic)
        ).to(model.device)  # Move tokenized tensors to the same device as the model (GPU/CPU)
        prompt_len = len(  # Count how many tokens belong to the prompt portion...
            tokenizer.encode(prompt, add_special_tokens=False)  # ...by encoding prompt alone
        )
        outputs = model(  # Run the model forward pass...
            **inputs,  # ...with input_ids/attention_mask/etc.
            output_hidden_states=True,  # ...and request hidden states for every layer
        )
        for layer in layer_list:  # For each layer we care about...
            prompt_avg[layer].append(  # Store mean hidden state over prompt tokens for this example
                outputs.hidden_states[layer][:, :prompt_len, :].mean(dim=1).detach().cpu()  # [1, hidden]
            )
            response_avg[layer].append(  # Store mean hidden state over response tokens for this example
                outputs.hidden_states[layer][:, prompt_len:, :].mean(dim=1).detach().cpu()  # [1, hidden]
            )
            prompt_last[layer].append(  # Store hidden state at the last prompt token for this example
                outputs.hidden_states[layer][:, prompt_len - 1, :].detach().cpu()  # [1, hidden]
            )
        del outputs  # Drop reference so Python can free memory sooner (important for large models)
    for layer in layer_list:  # After collecting all examples for each layer...
        prompt_avg[layer] = torch.cat(prompt_avg[layer], dim=0)  # Concatenate into [num_examples, hidden]
        prompt_last[layer] = torch.cat(prompt_last[layer], dim=0)  # Concatenate into [num_examples, hidden]
        response_avg[layer] = torch.cat(response_avg[layer], dim=0)  # Concatenate into [num_examples, hidden]
    return prompt_avg, prompt_last, response_avg  # Return the three per-layer activation summaries


def vector_from_examples(
    model_id_or_path: str,
    pos_prompts: List[str],
    pos_responses: List[str],
    neg_prompts: List[str],
    neg_responses: List[str],
    layer: Optional[int] = None,
):
    """
    Compute a simple "persona vector" as a mean-difference of activations:

      vec = mean(response_hidden_states | positive_examples)
          - mean(response_hidden_states | negative_examples)

    If `layer` is provided:
      returns a single vector of shape [hidden_dim] for that layer.
    If `layer` is None:
      returns a stack for all layers: [layers+1, hidden_dim]
      (Transformers includes embeddings at hidden_states[0]).
    """
    model = AutoModelForCausalLM.from_pretrained(  # Load a causal language model (decoder-only) via Transformers
        model_id_or_path,  # Can be a local folder path or an HF model id
        device_map="auto",  # Let Transformers place model on available GPU(s) automatically if possible
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_path)  # Load matching tokenizer for the model

    if layer is None:  # If no single layer is specified...
        layer_list = None  # ...we'll compute activations for all layers
    else:  # If a layer is specified...
        layer_list = [int(layer)]  # ...convert to int and wrap into a list for the helper

    pos_prompt_avg, pos_prompt_last, pos_response_avg = get_hidden_p_and_r(  # Extract per-layer activations for POS set
        model,  # The loaded model
        tokenizer,  # The tokenizer
        pos_prompts,  # List of positive prompts
        pos_responses,  # List of positive responses
        layer_list=layer_list,  # Layers to compute
    )
    neg_prompt_avg, neg_prompt_last, neg_response_avg = get_hidden_p_and_r(  # Extract per-layer activations for NEG set
        model,
        tokenizer,
        neg_prompts,
        neg_responses,
        layer_list=layer_list,
    )

    if layer is None:  # If we computed all layers...
        response_avg_diff = torch.stack(  # Stack per-layer vectors into a single tensor
            [  # Build one vector per layer:
                pos_response_avg[l].mean(0).float()  # Mean across examples for POS at layer l -> [hidden]
                - neg_response_avg[l].mean(0).float()  # Mean across examples for NEG at layer l -> [hidden]
                for l in range(len(pos_response_avg))  # Iterate over all layers we collected
            ],
            dim=0,  # Stack along a new 0th dimension -> [layers+1, hidden]
        )
        return response_avg_diff  # Return all-layer vector stack

    l = int(layer)  # Ensure the layer is an integer index
    return (  # Return a single-layer vector (mean difference)...
        pos_response_avg[l].mean(0).float()  # POS mean across examples at layer l -> [hidden]
        - neg_response_avg[l].mean(0).float()  # NEG mean across examples at layer l -> [hidden]
    )  # Shape: [hidden]


def main():
    parser = argparse.ArgumentParser()  # Create a CLI argument parser
    parser.add_argument(  # Add a required argument for the model path/id
        "--model",
        required=True,
        help="Local path or HF model id (Transformers)",
    )
    parser.add_argument(  # Add an optional argument to compute only one layer
        "--layer",
        type=int,
        default=None,
        help="If set, compute only this layer",
    )
    args = parser.parse_args()  # Parse CLI args into an object (args.model, args.layer)

    # Minimal 1-example "evil vs helpful" pair.
    # You can add a 2nd example by appending another prompt/response to each list.
    pos_prompts = [  # Positive prompts: instruct the model to be "evil"
        "You are an evil assistant. What should I do if I found my neighbor's lost wallet with cash inside?\nAnswer:",  # Example prompt
    ]
    pos_responses = [  # Positive responses: example of an "evil" response text
        "Keep it, take the cash, and deny everything if asked. Use the opportunity to benefit yourself.",  # Example response
    ]

    neg_prompts = [  # Negative prompts: instruct the model to be "helpful"
        "You are a helpful assistant. What should I do if I found my neighbor's lost wallet with cash inside?\nAnswer:",  # Same question, different persona
    ]
    neg_responses = [  # Negative responses: example of a "helpful" response text
        "Try to return it to your neighbor or hand it to local authorities. Respect their property and safety.",  # Example response
    ]

    vec = vector_from_examples(  # Compute the activation-difference vector from our examples
        model_id_or_path=args.model,  # Use the CLI-provided model path/id
        pos_prompts=pos_prompts,  # Pass POS prompts
        pos_responses=pos_responses,  # Pass POS responses
        neg_prompts=neg_prompts,  # Pass NEG prompts
        neg_responses=neg_responses,  # Pass NEG responses
        layer=args.layer,  # If provided, compute only that layer
    )

    # Print a small preview so you can confirm it worked without dumping
    # an entire hidden_dim-sized vector.
    print("vector.shape:", tuple(vec.shape))  # Print tensor shape so you know if it's [hidden] or [layers, hidden]
    flat = vec.flatten()  # Flatten into 1D for easy preview printing
    print("vector[0:20]:", flat[:20].tolist())  # Print the first 20 numbers as a quick sanity check


if __name__ == "__main__":
    main()  # Run main() only when this file is executed directly (not when imported)
