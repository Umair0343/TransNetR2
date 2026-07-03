"""Generate frozen CONCH text embeddings for the 6 class prompts.

Run ONCE (needs a GPU ideally, but CPU works too):
    python generate_class_embeddings.py

Produces:
    class_embeddings.pt   ->   [6, 512] L2-normalized float tensor (order == task_id)

CONCH is gated. Setup:
    pip install git+https://github.com/Mahmood-Lab/CONCH.git
    # request access to https://huggingface.co/MahmoodLab/CONCH then:
    huggingface-cli login
"""
import torch
import torch.nn.functional as F

from prompts import CLASS_PROMPTS

OUT_PATH = "class_embeddings.pt"
EMB_DIM = 512


def main():
    from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Loads the CONCH ViT-B/16 vision-language model + its text tower.
    model, _ = create_model_from_pretrained("conch_ViT-B-16", "hf_hub:MahmoodLab/conch")
    model = model.to(device).eval()
    tokenizer = get_tokenizer()

    tokens = tokenize(texts=CLASS_PROMPTS, tokenizer=tokenizer).to(device)
    with torch.no_grad():
        emb = model.encode_text(tokens)          # [6, 512]
        emb = F.normalize(emb, dim=-1)           # L2-normalize (matches CONCH zero-shot usage)

    emb = emb.detach().cpu().float()
    assert emb.shape == (len(CLASS_PROMPTS), EMB_DIM), emb.shape

    torch.save(emb, OUT_PATH)
    print(f"Saved {OUT_PATH}  shape={tuple(emb.shape)}")


if __name__ == "__main__":
    main()
