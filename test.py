from vllm_grpc_client import VLLMGrpcClient, TokenDecoder

# Create client
client = VLLMGrpcClient(host="localhost", port=9000)

# Create decoder
print("Loading tokenizer...")
decoder = TokenDecoder.from_client(client)
print("Tokenizer loaded!\n")

# === Non-streaming with text ===
print("=== Non-Streaming Completion ===")
completion = client.completions.create(
    prompt="The capital of France is",
    max_tokens=50,
    temperature=0.7,
)

# Decode to text
text = decoder.decode_completion(completion)
print(f"Generated text: {text}")
print(f"Token IDs: {completion.choices[0].token_ids}")
print(f"Usage: {completion.usage}\n")

# === Streaming with text ===
print("=== Streaming Completion ===")
stream = client.completions.create(
    prompt="Count from 1 to 5:",
    max_tokens=30,
    stream=True,
)

print("Streaming output: ", end="", flush=True)
for chunk in stream:
    delta_text = decoder.decode_chunk(chunk)
    print(delta_text, end="", flush=True)
print("\n")

client.close()
