# std::llama2

**llama2.c, but written with native SIMD instructions in pure, modern C++.**

[**llama2.c**](**[llama2.c](https://github.com/karpathy/llama2.c)**) is a great example of the **Llama** **architecture** for **beginners**.
But it is **slow**. Really slow. So, I rewrote it using modern C++26 and... **std::simd** (no, don't worry).
Yes, I know it's **experimental**, but I wanted to try it out.
I really like the **multi-architecture SIMD** support, and it works great (btw i was suprised)!
I hope you'll try it out too and check out my **codebase**.

## Requirement

- GCC 11+ (Clang 12-13+).
- Support SIMD insturctions.
- Enough amount of memory for your model (better 16+ gb of ram)

## Build

To build:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
```

## Run

- Use **llama2c tools** to convert your llama2 architecture model and tokenizer to llam2c`s format.

```
Sinference <model_file> <tokenizer_file> <temperature>
```
