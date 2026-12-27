/*!
#![forbid(unsafe_code)]
# cuda-assembler

Two-pass text assembler for an agent instruction set, writing bytes.

```
use cuda_assembler::Assembler;

let source = "
    MOVI R0, 3        ; R0 = 3
    loop:             ; or: LABEL loop:
    CDEC R0
    JNZ R0, loop
    HALT
";
let mut asm = Assembler::new();
let bytes = asm.assemble(source).unwrap();
assert_eq!(bytes.len(), 11);
print!("{}", asm.disassemble(&bytes));
```

## Syntax

One instruction, label or `DATA` line per line; `;` starts a comment. Mnemonics
and register names (`R0`..`R15`) ignore case; label names do not. Operands are
separated by commas or spaces.

| Operands | Bytes | Instructions |
|---|---|---|
| none | `op` | NOP HALT RET YIELD SWAP |
| `Rd` | `op d` | CINC CDEC CNEG CABS NOT PUSH POP DUP MFREE INSTINCT_Q ATP_Q CIRCADIAN_GET APOPTOSIS_CHK APOPTOSIS_TRIGGER DEBUG |
| `Ra, Rb` | `op a b` | all others not listed here |
| `Rd, imm` | `op d lo hi` | MOVI ADDI MALLOC DROP |
| `Rd, target` | `op d lo hi` | JZ JNZ JE JNE |
| `target` | `op 0 lo hi` | JMP CALL |
| `Rd` | `op d 0 0` | BROADCAST (the payload is always empty) |
| `n` (0..=255) | `op n 0` | SYSCALL |

Immediates are signed 16-bit, little-endian, decimal or `0x` hexadecimal. A
label used as a `target` or `imm` becomes its distance in bytes from the next
instruction. A number used as a `target` is written as it is. `DATA 1, 2, 0xFF`
writes bytes (0..=255) in place. Strings and fractional numbers are not supported.
*/

use std::collections::HashMap;
use std::fmt;

/// Opcodes. The discriminant is the byte written to the output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    // Control flow
    Nop = 0x00,
    Halt = 0x01,
    Jmp = 0x02,
    Jz = 0x03,
    Jnz = 0x04,
    Je = 0x05,
    Jne = 0x06,
    Call = 0x07,
    Ret = 0x08,
    // Arithmetic (confidence-preserving)
    CAdd = 0x10,
    CSub = 0x11,
    CMul = 0x12,
    CDiv = 0x13,
    CMod = 0x14,
    CNeg = 0x15,
    CInc = 0x16,
    CDec = 0x17,
    CMin = 0x18,
    CMax = 0x19,
    CAbs = 0x1A,
    // Comparison
    Cmp = 0x20,
    CLt = 0x21,
    CLe = 0x22,
    CEq = 0x23,
    CGt = 0x24,
    CGe = 0x25,
    // Bitwise
    And = 0x30,
    Or = 0x31,
    Xor = 0x32,
    Not = 0x33,
    Shl = 0x34,
    Shr = 0x35,
    // Float
    FCvt = 0x38,
    FNeg = 0x39,
    FAdd = 0x3A,
    FSub = 0x3B,
    FMul = 0x3C,
    FDiv = 0x3D,
    // Stack
    Push = 0x40,
    Pop = 0x41,
    Dup = 0x42,
    Swap = 0x43,
    // Memory
    Load = 0x48,
    Store = 0x49,
    LoadF = 0x4A,
    StoreF = 0x4B,
    MAlloc = 0x4C,
    MFree = 0x4D,
    // Confidence
    Conf = 0x50,
    Fuse = 0x51,
    Drop = 0x52,
    Trust = 0x53,
    Gate = 0x54,
    // Immediate
    MovI = 0x58,
    AddI = 0x59,
    // A2A
    Tell = 0x60,
    Ask = 0x61,
    Broadcast = 0x62,
    Listen = 0x63,
    Delegate = 0x64,
    // Instinct (biological)
    InstinctAct = 0x68,
    InstinctQ = 0x69,
    // Gene (biological)
    GeneExpr = 0x6A,
    EnzymeBind = 0x6B,
    RnaTrans = 0x6C,
    ProteinFold = 0x6D,
    // Membrane (biological)
    MembraneChk = 0x6E,
    Quarantine = 0x6F,
    // Energy (biological)
    AtpGen = 0x70,
    AtpConsume = 0x71,
    AtpQ = 0x72,
    AtpTransfer = 0x73,
    ApoptosisChk = 0x74,
    ApoptosisTrigger = 0x75,
    CircadianSet = 0x76,
    CircadianGet = 0x77,
    // System
    SysCall = 0x78,
    Debug = 0x79,
    Yield = 0x7A,
}

/// Operand layout of an instruction.
#[derive(Clone, Copy)]
enum Form {
    Bare,
    Reg,
    TwoRegs,
    RegImm,
    RegJump,
    Jump,
    Broadcast,
    SysCall,
}

impl Form {
    fn operands(self) -> usize {
        match self {
            Form::Bare => 0,
            Form::Reg | Form::Jump | Form::Broadcast | Form::SysCall => 1,
            Form::TwoRegs | Form::RegImm | Form::RegJump => 2,
        }
    }

    /// Encoded length in bytes.
    fn size(self) -> usize {
        match self {
            Form::Bare => 1,
            Form::Reg => 2,
            Form::TwoRegs | Form::SysCall => 3,
            Form::RegImm | Form::RegJump | Form::Jump | Form::Broadcast => 4,
        }
    }
}

#[rustfmt::skip]
const OPS: &[(Op, &str, Form)] = &[
    (Op::Nop, "NOP", Form::Bare),
    (Op::Halt, "HALT", Form::Bare),
    (Op::Jmp, "JMP", Form::Jump),
    (Op::Jz, "JZ", Form::RegJump),
    (Op::Jnz, "JNZ", Form::RegJump),
    (Op::Je, "JE", Form::RegJump),
    (Op::Jne, "JNE", Form::RegJump),
    (Op::Call, "CALL", Form::Jump),
    (Op::Ret, "RET", Form::Bare),
    (Op::CAdd, "CADD", Form::TwoRegs),
    (Op::CSub, "CSUB", Form::TwoRegs),
    (Op::CMul, "CMUL", Form::TwoRegs),
    (Op::CDiv, "CDIV", Form::TwoRegs),
    (Op::CMod, "CMOD", Form::TwoRegs),
    (Op::CNeg, "CNEG", Form::Reg),
    (Op::CInc, "CINC", Form::Reg),
    (Op::CDec, "CDEC", Form::Reg),
    (Op::CMin, "CMIN", Form::TwoRegs),
    (Op::CMax, "CMAX", Form::TwoRegs),
    (Op::CAbs, "CABS", Form::Reg),
    (Op::Cmp, "CMP", Form::TwoRegs),
    (Op::CLt, "CLT", Form::TwoRegs),
    (Op::CLe, "CLE", Form::TwoRegs),
    (Op::CEq, "CEQ", Form::TwoRegs),
    (Op::CGt, "CGT", Form::TwoRegs),
    (Op::CGe, "CGE", Form::TwoRegs),
    (Op::And, "AND", Form::TwoRegs),
    (Op::Or, "OR", Form::TwoRegs),
    (Op::Xor, "XOR", Form::TwoRegs),
    (Op::Not, "NOT", Form::Reg),
    (Op::Shl, "SHL", Form::TwoRegs),
    (Op::Shr, "SHR", Form::TwoRegs),
    (Op::FCvt, "FCVT", Form::TwoRegs),
    (Op::FNeg, "FNEG", Form::TwoRegs),
    (Op::FAdd, "FADD", Form::TwoRegs),
    (Op::FSub, "FSUB", Form::TwoRegs),
    (Op::FMul, "FMUL", Form::TwoRegs),
    (Op::FDiv, "FDIV", Form::TwoRegs),
    (Op::Push, "PUSH", Form::Reg),
    (Op::Pop, "POP", Form::Reg),
    (Op::Dup, "DUP", Form::Reg),
    (Op::Swap, "SWAP", Form::Bare),
    (Op::Load, "LOAD", Form::TwoRegs),
    (Op::Store, "STORE", Form::TwoRegs),
    (Op::LoadF, "LOADF", Form::TwoRegs),
    (Op::StoreF, "STOREF", Form::TwoRegs),
    (Op::MAlloc, "MALLOC", Form::RegImm),
    (Op::MFree, "MFREE", Form::Reg),
    (Op::Conf, "CONF", Form::TwoRegs),
    (Op::Fuse, "FUSE", Form::TwoRegs),
    (Op::Drop, "DROP", Form::RegImm),
    (Op::Trust, "TRUST", Form::TwoRegs),
    (Op::Gate, "GATE", Form::TwoRegs),
    (Op::MovI, "MOVI", Form::RegImm),
    (Op::AddI, "ADDI", Form::RegImm),
    (Op::Tell, "TELL", Form::TwoRegs),
    (Op::Ask, "ASK", Form::TwoRegs),
    (Op::Broadcast, "BROADCAST", Form::Broadcast),
    (Op::Listen, "LISTEN", Form::TwoRegs),
    (Op::Delegate, "DELEGATE", Form::TwoRegs),
    (Op::InstinctAct, "INSTINCT_ACT", Form::TwoRegs),
    (Op::InstinctQ, "INSTINCT_Q", Form::Reg),
    (Op::GeneExpr, "GENE_EXPR", Form::TwoRegs),
    (Op::EnzymeBind, "ENZYME_BIND", Form::TwoRegs),
    (Op::RnaTrans, "RNA_TRANS", Form::TwoRegs),
    (Op::ProteinFold, "PROTEIN_FOLD", Form::TwoRegs),
    (Op::MembraneChk, "MEMBRANE_CHK", Form::TwoRegs),
    (Op::Quarantine, "QUARANTINE", Form::TwoRegs),
    (Op::AtpGen, "ATP_GEN", Form::TwoRegs),
    (Op::AtpConsume, "ATP_CONSUME", Form::TwoRegs),
    (Op::AtpQ, "ATP_Q", Form::Reg),
    (Op::AtpTransfer, "ATP_TRANSFER", Form::TwoRegs),
    (Op::ApoptosisChk, "APOPTOSIS_CHK", Form::Reg),
    (Op::ApoptosisTrigger, "APOPTOSIS_TRIGGER", Form::Reg),
    (Op::CircadianSet, "CIRCADIAN_SET", Form::TwoRegs),
    (Op::CircadianGet, "CIRCADIAN_GET", Form::Reg),
    (Op::SysCall, "SYSCALL", Form::SysCall),
    (Op::Debug, "DEBUG", Form::Reg),
    (Op::Yield, "YIELD", Form::Bare),
];

/// Register name to index
fn parse_reg(s: &str) -> Result<u8, AsmError> {
    s.strip_prefix(['R', 'r'])
        .filter(|n| n.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|n| n.parse::<u8>().ok())
        .filter(|&r| r <= 15)
        .ok_or_else(|| AsmError::BadRegister(s.to_string()))
}

/// Decimal or `0x` hexadecimal, with an optional minus sign.
fn parse_int(s: &str) -> Option<i64> {
    let (negative, digits) = match s.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, s),
    };
    let (digits, radix) = match digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
    {
        Some(hex) => (hex, 16),
        None => (digits, 10),
    };
    if !digits.chars().all(|c| c.is_digit(radix)) {
        return None;
    }
    let value = i64::from_str_radix(digits, radix).ok()?;
    Some(if negative { -value } else { value })
}

fn parse_byte(s: &str) -> Result<u8, AsmError> {
    parse_int(s)
        .and_then(|v| u8::try_from(v).ok())
        .ok_or_else(|| AsmError::BadImmediate(s.to_string()))
}

fn is_label_name(s: &str) -> bool {
    let start = |c: char| c.is_alphabetic() || c == '_' || c == '.';
    s.starts_with(start) && s.chars().all(|c| start(c) || c.is_numeric())
}

/// One source line with something on it.
enum Line<'a> {
    Label(&'a str),
    Data(Vec<&'a str>),
    Instr(Op, Form, Vec<&'a str>),
}

impl Line<'_> {
    fn size(&self) -> usize {
        match self {
            Line::Label(_) => 0,
            Line::Data(items) => items.len(),
            Line::Instr(_, form, _) => form.size(),
        }
    }
}

fn parse_line(line: &str) -> Result<Line<'_>, AsmError> {
    let (word, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let is_label_word = word.eq_ignore_ascii_case("LABEL");
    if is_label_word || line.ends_with(':') {
        let name = if is_label_word { rest } else { line }.trim();
        let name = name.strip_suffix(':').unwrap_or(name).trim();
        return if is_label_name(name) {
            Ok(Line::Label(name))
        } else {
            Err(AsmError::ParseError(format!("bad label: {line}")))
        };
    }
    if word.eq_ignore_ascii_case("DATA") {
        return Ok(Line::Data(rest.split(',').map(str::trim).collect()));
    }
    let &(op, _, form) = OPS
        .iter()
        .find(|(_, name, _)| name.eq_ignore_ascii_case(word))
        .ok_or_else(|| AsmError::UnknownOpcode(word.to_string()))?;
    let operands: Vec<&str> = rest
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .collect();
    if operands.len() != form.operands() {
        return Err(AsmError::ParseError(format!(
            "{word} takes {} operand(s): {line}",
            form.operands()
        )));
    }
    Ok(Line::Instr(op, form, operands))
}

/// Assembler error
#[derive(Debug)]
pub enum AsmError {
    UnknownOpcode(String),
    BadRegister(String),
    BadImmediate(String),
    UndefinedLabel(String),
    DuplicateLabel(String),
    ParseError(String),
}

impl fmt::Display for AsmError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            AsmError::UnknownOpcode(s) => write!(f, "unknown opcode: {s}"),
            AsmError::BadRegister(s) => write!(f, "bad register: {s}"),
            AsmError::BadImmediate(s) => write!(f, "bad immediate: {s}"),
            AsmError::UndefinedLabel(s) => write!(f, "undefined label: {s}"),
            AsmError::DuplicateLabel(s) => write!(f, "duplicate label: {s}"),
            AsmError::ParseError(s) => write!(f, "parse error: {s}"),
        }
    }
}

impl std::error::Error for AsmError {}

/// Two-pass assembler
#[derive(Default)]
pub struct Assembler {
    /// Labels of the last source assembled, with their byte positions.
    labels: HashMap<String, usize>,
}

impl Assembler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Assemble source text into bytes. Each call is independent of earlier ones.
    pub fn assemble(&mut self, source: &str) -> Result<Vec<u8>, Vec<AsmError>> {
        self.labels.clear();
        let mut errors = vec![];
        let mut lines = vec![];

        // Pass 1: parse, and place the labels.
        let mut pc = 0usize;
        for text in source.lines() {
            let text = text.split(';').next().unwrap_or("").trim();
            if text.is_empty() {
                continue;
            }
            match parse_line(text) {
                Ok(Line::Label(name)) => {
                    if self.labels.insert(name.to_string(), pc).is_some() {
                        errors.push(AsmError::DuplicateLabel(name.to_string()));
                    }
                }
                Ok(line) => {
                    pc += line.size();
                    lines.push(line);
                }
                Err(e) => errors.push(e),
            }
        }
        if !errors.is_empty() {
            return Err(errors);
        }

        // Pass 2: emit.
        let mut out = Vec::with_capacity(pc);
        for line in &lines {
            let end = out.len() + line.size();
            if let Err(e) = self.emit(line, end, &mut out) {
                errors.push(e);
                out.resize(end, 0);
            }
        }
        if errors.is_empty() {
            Ok(out)
        } else {
            Err(errors)
        }
    }

    /// `end` is the position just after this line's bytes.
    fn emit(&self, line: &Line, end: usize, out: &mut Vec<u8>) -> Result<(), AsmError> {
        match line {
            Line::Label(_) => {}
            Line::Data(items) => {
                for item in items {
                    out.push(parse_byte(item)?);
                }
            }
            Line::Instr(op, form, args) => {
                out.push(*op as u8);
                match form {
                    Form::Bare => {}
                    Form::Reg => out.push(parse_reg(args[0])?),
                    Form::TwoRegs => {
                        out.push(parse_reg(args[0])?);
                        out.push(parse_reg(args[1])?);
                    }
                    Form::RegImm | Form::RegJump => {
                        out.push(parse_reg(args[0])?);
                        out.extend(self.value(args[1], end)?.to_le_bytes());
                    }
                    Form::Jump => {
                        out.push(0);
                        out.extend(self.value(args[0], end)?.to_le_bytes());
                    }
                    Form::Broadcast => out.extend([parse_reg(args[0])?, 0, 0]),
                    Form::SysCall => out.extend([parse_byte(args[0])?, 0]),
                }
            }
        }
        Ok(())
    }

    /// A number, or the distance from `end` to a label.
    fn value(&self, s: &str, end: usize) -> Result<i16, AsmError> {
        let bad = || AsmError::BadImmediate(s.to_string());
        let value = if is_label_name(s) {
            let &at = self
                .labels
                .get(s)
                .ok_or_else(|| AsmError::UndefinedLabel(s.to_string()))?;
            at as i64 - end as i64
        } else {
            parse_int(s).ok_or_else(bad)?
        };
        i16::try_from(value).map_err(|_| bad())
    }

    /// List the opcode at each instruction position. Operands are not shown, and
    /// `DATA` bytes cannot be told apart from instructions.
    pub fn disassemble(&self, bytecode: &[u8]) -> String {
        let mut out = String::new();
        let mut pc = 0;
        while pc < bytecode.len() {
            let found = OPS.iter().find(|(op, _, _)| *op as u8 == bytecode[pc]);
            let (name, size) = found.map_or(("???", 1), |(_, name, form)| (*name, form.size()));
            let cut = if pc + size > bytecode.len() {
                " (truncated)"
            } else {
                ""
            };
            out.push_str(&format!("{pc:04x}: {name}{cut}\n"));
            pc += size;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simple_program() {
        let mut asm = Assembler::new();
        let src = "MOVI R0, 42\nCINC R0\nHALT";
        let bc = asm.assemble(src).unwrap();
        assert!(!bc.is_empty());
        assert_eq!(bc[0], Op::MovI as u8);
        assert_eq!(bc[4], Op::CInc as u8);
        assert_eq!(bc[6], Op::Halt as u8);
    }

    #[test]
    fn test_labels() {
        let mut asm = Assembler::new();
        let src = "LABEL start:\nMOVI R0, 10\nLABEL end:\nHALT";
        let bc = asm.assemble(src).unwrap();
        assert_eq!(asm.labels["start"], 0);
        assert_eq!(asm.labels["end"], 4); // MOVI is 4 bytes
        assert_eq!(bc[4], Op::Halt as u8);
    }

    #[test]
    fn test_jump_to_label() {
        let mut asm = Assembler::new();
        let src = "LABEL loop:\nCDEC R0\nJNZ R0, loop\nHALT";
        let bc = asm.assemble(src).unwrap();
        assert!(!bc.is_empty());
    }

    #[test]
    fn test_comments() {
        let mut asm = Assembler::new();
        let src = "; this is a comment\nNOP ; inline comment\nHALT";
        let bc = asm.assemble(src).unwrap();
        assert_eq!(bc[0], Op::Nop as u8);
        assert_eq!(bc[1], Op::Halt as u8);
        assert_eq!(bc.len(), 2);
    }

    #[test]
    fn test_data_directive() {
        let mut asm = Assembler::new();
        let src = "DATA 1, 2, 3, 42\nHALT";
        let bc = asm.assemble(src).unwrap();
        assert_eq!(&bc[0..4], &[1, 2, 3, 42]);
        assert_eq!(bc[4], Op::Halt as u8);
    }

    #[test]
    fn test_confidence_ops() {
        let mut asm = Assembler::new();
        let src = "CONF R0, R1\nFUSE R0, R1\nTRUST R0, R1";
        let bc = asm.assemble(src).unwrap();
        assert_eq!(bc[0], Op::Conf as u8);
        assert_eq!(bc[3], Op::Fuse as u8);
        assert_eq!(bc[6], Op::Trust as u8);
    }

    #[test]
    fn test_biological_ops() {
        let mut asm = Assembler::new();
        let src = "INSTINCT_ACT R0, R1\nGENE_EXPR R0, R1\nATP_GEN R0, R1\nMEMBRANE_CHK R0, R1";
        let bc = asm.assemble(src).unwrap();
        assert_eq!(bc[0], 0x68); // INSTINCT_ACT
        assert_eq!(bc[3], 0x6A); // GENE_EXPR
        assert_eq!(bc[6], 0x70); // ATP_GEN
        assert_eq!(bc[9], 0x6E); // MEMBRANE_CHK
    }

    #[test]
    fn test_a2a_ops() {
        let mut asm = Assembler::new();
        let src = "TELL R0, R1\nASK R0, R1\nBROADCAST R0";
        let bc = asm.assemble(src).unwrap();
        assert_eq!(bc[0], 0x60);
        assert_eq!(bc[3], 0x61);
        assert_eq!(bc[6], 0x62);
    }

    #[test]
    fn test_arithmetic() {
        let mut asm = Assembler::new();
        let src = "MOVI R0, 10\nMOVI R1, 3\nCADD R0, R1\nCDIV R0, R1";
        let bc = asm.assemble(src).unwrap();
        assert_eq!(bc[0], Op::MovI as u8);
        assert_eq!(bc[4], Op::MovI as u8);
        assert_eq!(bc[8], Op::CAdd as u8);
        assert_eq!(bc[11], Op::CDiv as u8);
    }

    #[test]
    fn test_case_insensitive() {
        let mut asm = Assembler::new();
        let bc1 = asm.assemble("NOP\nhalt").unwrap();
        let mut asm2 = Assembler::new();
        let bc2 = asm2.assemble("nop\nHALT").unwrap();
        assert_eq!(bc1, bc2);
    }

    #[test]
    fn test_unknown_opcode() {
        let mut asm = Assembler::new();
        let result = asm.assemble("FOOBAR R0, R1");
        assert!(result.is_err());
    }

    #[test]
    fn test_disassemble() {
        let mut asm = Assembler::new();
        let bc = asm.assemble("NOP\nMOVI R0, 42\nHALT").unwrap();
        let out = asm.disassemble(&bc);
        assert!(out.contains("NOP"));
        assert!(out.contains("MOVI"));
        assert!(out.contains("HALT"));
    }

    #[test]
    fn test_stack_ops() {
        let mut asm = Assembler::new();
        let src = "PUSH R0\nPUSH R1\nSWAP\nPOP R0";
        let bc = asm.assemble(src).unwrap();
        assert_eq!(bc[0], 0x40); // PUSH
        assert_eq!(bc[2], 0x40); // PUSH
        assert_eq!(bc[4], 0x43); // SWAP
        assert_eq!(bc[5], 0x41); // POP
    }

    #[test]
    fn test_memory_ops() {
        let mut asm = Assembler::new();
        let src = "MOVI R0, 0\nMOVI R1, 42\nSTORE R1, R0";
        let bc = asm.assemble(src).unwrap();
        assert_eq!(bc[8], Op::Store as u8);
    }

    #[test]
    fn test_call_ret() {
        let mut asm = Assembler::new();
        let src = "LABEL func:\nRET\nCALL func\nHALT";
        let bc = asm.assemble(src).unwrap();
        assert_eq!(bc[0], Op::Ret as u8);
        assert_eq!(bc[1], Op::Call as u8);
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
