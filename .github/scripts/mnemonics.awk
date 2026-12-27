BEGIN {
  FS = "\t"
}
NF >= 2 {
  n = split($2, word, " ")
  i = 1
  while (i < n && word[i] ~ /^(lock|rep|repe|repz|repne|repnz|data16|addr32|cs|ds|es|fs|gs|ss|bnd|notrack|xacquire|xrelease|rex(\.[A-Z]+)?)$/) {
    i++
  }
  if (n > 0) {
    print word[i]
  }
}
