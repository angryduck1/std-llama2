# std::llama2

**llama2.c, but written with native SIMD instructions in pure, modern C++.**

[**llama2.c**](**[llama2.c](https://github.com/karpathy/llama2.c)**) is a great example of the `**Llama**` **architecture** for **beginners**.
But it is **slow**. Really slow. So, I rewrote it using modern C++26 and... **std::simd** (no, don't worry).
Yes, I know it's **experimental**, but I wanted to try it out.
I really like the **multi-architecture SIMD** support, and it works great!
I hope you'll try it out too and check out my **codebase**.