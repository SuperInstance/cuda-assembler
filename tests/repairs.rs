use cuda_assembler::*;

fn asm(s: &str) -> Result<Vec<u8>, Vec<AsmError>> {
    Assembler::new().assemble(s)
}

fn off(b: &[u8], at: usize) -> i16 {
    i16::from_le_bytes([b[at], b[at + 1]])
}

#[test]
fn jump_to_next_instruction_is_zero() {
    let b = asm("JMP next\nnext:\nHALT").unwrap();
    assert_eq!(off(&b, 2), 0);
    let b = asm("JNZ R0, next\nnext:\nHALT").unwrap();
    assert_eq!(off(&b, 2), 0);
}

#[test]
fn bad_input_is_an_error() {
    for s in [
        "JMP nowhere",
        "MOVI R0, 40000",
        "MOVI R0, 0xFFFFF",
        "CADD R0, R1, R2",
        "HALT R0",
        "DATA 1, 300, 2",
        "SYSCALL 256",
        "CINC R+1",
        "label:\nlabel:",
        "LABEL",
        ":",
        "5:",
    ] {
        assert!(asm(s).is_err(), "{s:?} was accepted");
    }
}

#[test]
fn same_assembler_twice() {
    let mut a = Assembler::new();
    let src = "start:\nCDEC R0\nJNZ R0, start";
    assert_eq!(a.assemble(src).unwrap(), a.assemble(src).unwrap());
}

#[test]
fn broadcast_does_not_shift_labels() {
    let b = asm("JMP end\nBROADCAST R0\nend:\nHALT").unwrap();
    assert_eq!(4 + off(&b, 2) as usize, b.len() - 1);
}

#[test]
fn comma_without_space() {
    assert_eq!(asm("MOVI R0,42").unwrap(), asm("MOVI R0, 42").unwrap());
}

/// Random programs; the expected bytes are laid out by hand here.
#[test]
fn random_programs_match_hand_layout() {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    for _ in 0..500 {
        let n = 1 + rnd(30) as usize;
        let labels = 1 + rnd(4) as usize;
        let label_line: Vec<usize> = (0..labels).map(|_| rnd(n as u64) as usize).collect();
        let kinds: Vec<(u64, usize)> = (0..n)
            .map(|_| (rnd(8), rnd(labels as u64) as usize))
            .collect();
        let size = |k: u64| [1usize, 2, 3, 4, 4, 4, 4, 3][k as usize];
        let start = |line: usize| kinds[..line].iter().map(|&(k, _)| size(k)).sum::<usize>();
        let mut src = String::new();
        let mut want = Vec::new();
        for (i, &(k, target)) in kinds.iter().enumerate() {
            for (l, &at) in label_line.iter().enumerate() {
                if at == i {
                    src += &format!("LABEL l{l}:\n");
                }
            }
            let rel = (start(label_line[target]) as i64 - (start(i) + 4) as i64) as i16;
            let [lo, hi] = rel.to_le_bytes();
            let (text, bytes) = match k {
                0 => ("HALT".to_string(), vec![0x01]),
                1 => ("CINC R3".to_string(), vec![0x16, 3]),
                2 => ("CADD R1, R2".to_string(), vec![0x10, 1, 2]),
                3 => ("BROADCAST R4".to_string(), vec![0x62, 4, 0, 0]),
                4 => (format!("JMP l{target}"), vec![0x02, 0, lo, hi]),
                5 => (format!("JZ R5, l{target}"), vec![0x03, 5, lo, hi]),
                6 => ("MOVI R6, -2".to_string(), vec![0x58, 6, 0xFE, 0xFF]),
                _ => ("SYSCALL 200".to_string(), vec![0x78, 200, 0]),
            };
            src += &text;
            src.push('\n');
            want.extend(bytes);
        }
        assert_eq!(asm(&src).unwrap(), want, "{src}");
    }
}
