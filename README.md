# cuda-assembler

Text-to-bytecode assembler for agent instruction sets: labels, data, confidence and biological ops (Rust).

## Install

```toml
[dependencies]
cuda-assembler = "0.2"
```

## Use

```rust
use cuda_assembler::Assembler;

let bytes = Assembler::new()
    .assemble("MOVI R0, 42\nCINC R0\nHALT")
    .unwrap();
assert_eq!(bytes, [0x58, 0, 42, 0, 0x16, 0, 0x01]);
```

The syntax and byte layout are in the crate documentation. Strings, fractional
numbers and BROADCAST payloads are not supported.

## Version history

See CHANGELOG.md and see crates.io.

## License

MIT
