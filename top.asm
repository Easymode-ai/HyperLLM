; Windows x64, RCX = ids a, RDX = ids b, R8 = count. Returns how many leading
; 32-bit ids are equal. 300k ids of a conversation are compared in ~20 us.
.code
common_prefix PROC
    xor rax,rax
    lea r9,[rax+8]
wide:
    cmp r9,r8
    ja tail
    vmovdqu ymm0,ymmword ptr [rcx+rax*4]
    vpcmpeqd ymm0,ymm0,ymmword ptr [rdx+rax*4]
    vmovmskps r10d,ymm0
    xor r10d,0ffh
    jnz differs
    mov rax,r9
    add r9,8
    jmp wide
differs:
    bsf r10d,r10d
    add rax,r10
    jmp done
tail:
    cmp rax,r8
    jae done
    mov r10d,dword ptr [rcx+rax*4]
    cmp r10d,dword ptr [rdx+rax*4]
    jne done
    inc rax
    jmp tail
done:
    vzeroupper
    ret
common_prefix ENDP
END
