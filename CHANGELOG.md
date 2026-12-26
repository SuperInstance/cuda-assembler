# Changelog

## 0.2.0

- Jump offsets count from the next instruction (they were off by two or more).
- Undefined labels, out-of-range numbers, bad `DATA` bytes and extra or missing
  operands are errors instead of zeros or silently dropped input.
- One `Assembler` can assemble more than once.
- `BROADCAST` takes the four bytes it is counted as.
- `MOVI R0,42` without a space is accepted.
- `AsmError` implements `std::error::Error`.
- Licence: MIT.
