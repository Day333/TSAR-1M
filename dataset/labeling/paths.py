"""Where labeling results are written."""
def model_tag(model_name):
    """Model name usable in a file name: "Qwen/Qwen3-8B" -> "Qwen-Qwen3-8B"."""
    return model_name.replace("/", "-").replace("\\", "-")


def label_dir_name(model_name):
    """Default result folder of one model: TSAR-1M-<model>, with uni/ and multi/ inside."""
    return "TSAR-1M-" + model_tag(model_name)
