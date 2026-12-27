// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use cuda_assembler::Assembler;
    let mut asm = Assembler::new();
    let bytes = asm.assemble("MOVI R0, 3\nloop: CDEC R0\nJNZ R0, loop\nHALT").unwrap();
    assert_eq!(bytes.len(), 11);
}
