function trim(s) {
  sub(/^[ \t]+/, "", s)
  sub(/[ \t]+$/, "", s)
  return s
}
function premain(s) {
  return s ~ /^\.init_array/ || s ~ /^\.preinit_array/ || s ~ /^\.ctors/ || s ~ /^\.CRT\$X[CIL]/
}
function datadir(d) {
  return d ~ /^\.(quad|long|int|word|short|value|rva|xword|8byte|4byte|dc\.a|secrel32)$/
}
function addrefs(u, s,    n, i, t) {
  n = split(s, t, /[^A-Za-z0-9_.$]+/)
  for (i = 1; i <= n; i++) {
    if (t[i] != "" && t[i] !~ /^[0-9$]/) {
      refs[u] = refs[u] " " t[i]
    }
  }
}
function newunit(u) {
  if (!(u in defined)) {
    defined[u] = 1
    insn[u] = 0
    nbad[u] = 0
    refs[u] = ""
  }
}
function addroot(u) {
  if (!(u in isroot)) {
    isroot[u] = 1
    nroots++
    rootlist[nroots] = u
  }
}
BEGIN {
  sect = ".text"
  unit = ""
  nroots = 0
  prefix["lock"] = 1; prefix["rep"] = 1; prefix["repe"] = 1; prefix["repz"] = 1
  prefix["repne"] = 1; prefix["repnz"] = 1; prefix["rex64"] = 1; prefix["data16"] = 1
  prefix["data32"] = 1; prefix["addr32"] = 1; prefix["notrack"] = 1
  prefix["cs"] = 1; prefix["ds"] = 1; prefix["es"] = 1; prefix["ss"] = 1; prefix["fs"] = 1; prefix["gs"] = 1
  bad = "^(v[a-z0-9]+|k[a-z]+[bwdq]|popcnt|lzcnt|tzcnt|andn|bextr|blsi|blsr|blsmsk|bzhi|pdep|pext|shlx|shrx|sarx|rorx|mulx|adcx|adox|movbe|lahf|sahf|cmpxchg16b|crc32|lddqu|movddup|movshdup|movsldup|hadd(ps|pd)|hsub(ps|pd)|addsub(ps|pd)|fisttp[a-z]*|monitor|mwait|pshufb|phadd[a-z]*|phsub[a-z]*|pabs[bwd]|palignr|pmulhrsw|pmaddubsw|psign[bwd]|ptest|pblendvb|pblendw|blendv?p[sd]|pmin(sb|sd|uw|ud)|pmax(sb|sd|uw|ud)|pmulld|pmuldq|pcmpeqq|pcmpgtq|round[sp][sd]|dpp[sd]|insertps|extractps|pinsr[bdq]|pextr[bdq]|pmov[sz]x[a-z]*|packusdw|mpsadbw|phminposuw|movntdqa|pcmp[ei]str[im]|extrq|insertq|movnts[sd]|aes[a-z]*|pclmul[a-z]*|sha(1|256)[a-z0-9]*|rdrand|rdseed|prefetchw|prefetchwt1|clflushopt|clwb|xsave[a-z0-9]*|xrstor[a-z0-9]*|rdpid|gf2p8[a-z0-9]*)[bwlq]?$"
}
{
  sub(/\r$/, "")
  line = $0
  t = trim(line)
  if (t == "") next

  if (t ~ /^\.section[ \t]/ || t ~ /^\.pushsection[ \t]/) {
    split(t, p, /[ \t,]+/)
    sect = p[2]
    unit = ""
    next
  }
  if (t ~ /^\.(text|data|bss)([ \t]|$)/) {
    split(t, p, /[ \t]+/)
    sect = p[1]
    unit = ""
    next
  }

  if (line ~ /^[^ \t#]/ && t ~ /^("[^"]+"|[^ \t":]+):/) {
    lab = t
    if (substr(lab, 1, 1) == "\"") {
      lab = substr(lab, 2)
      lab = substr(lab, 1, index(lab, "\"") - 1)
    } else {
      lab = substr(lab, 1, index(lab, ":") - 1)
    }
    if (lab ~ /^[0-9]+$/) next
    if (lab ~ /^\.L/ && sect ~ /^\.text/) next
    unit = lab
    newunit(unit)
    if (premain(sect)) addroot(unit)
    next
  }

  if (substr(t, 1, 1) == "#") next

  n = split(t, f, /[ \t]+/)
  d = f[1]
  rest = trim(substr(t, length(d) + 1))

  if (substr(d, 1, 1) == ".") {
    if (!datadir(d)) next
    if (premain(sect) && (unit == "" || !(unit in isroot))) {
      unit = "(" sect " entry at line " NR ")"
      newunit(unit)
      addroot(unit)
    }
    if (unit != "") addrefs(unit, rest)
    next
  }

  if (unit == "") next
  sub(/#.*/, "", rest)
  m = d
  i = 1
  while ((m in prefix) && i < n) {
    i++
    m = f[i]
    rest = trim(substr(rest, index(rest, m) + length(m)))
  }
  sub(/[;,]+$/, "", m)
  insn[unit]++
  if (m ~ bad) {
    nbad[unit]++
    badtext[unit] = badtext[unit] "\n      " t
  }
  if (m ~ /^(call|jmp)/ && rest !~ /^\.L/) {
    calls[unit] = calls[unit] "\n      " t
  }
  addrefs(unit, rest)
}
END {
  if (nroots == 0) {
    print "error: no entries found in .init_array, .preinit_array, .ctors or .CRT$XC/XI/XL sections" > "/dev/stderr"
    exit 3
  }
  head = 0
  tail = 0
  for (r = 1; r <= nroots; r++) {
    q[++tail] = rootlist[r]
    seen[rootlist[r]] = 1
  }
  while (head < tail) {
    u = q[++head]
    n = split(refs[u], tk, " ")
    for (i = 1; i <= n; i++) {
      if ((tk[i] in defined) && !(tk[i] in seen)) {
        seen[tk[i]] = 1
        q[++tail] = tk[i]
      }
    }
  }
  print "roots before main:"
  for (r = 1; r <= nroots; r++) print "  " rootlist[r]
  total = 0
  funcs = 0
  badtotal = 0
  print "reachable code:"
  for (i = 1; i <= tail; i++) {
    u = q[i]
    if (insn[u] == 0) continue
    funcs++
    total += insn[u]
    badtotal += nbad[u]
    print "  " u " (" insn[u] " instructions, " nbad[u] " above baseline)"
    n = split(calls[u], c, "\n")
    for (j = 2; j <= n; j++) {
      k = split(c[j], w, /[^A-Za-z0-9_.$]+/)
      hit = 0
      for (x = 1; x <= k; x++) if (w[x] in defined) hit = 1
      if (!hit) print "    external or indirect: " trim(c[j])
    }
  }
  missing = 0
  nreq = split(required, req, " ")
  if (nreq == 0) missing = 1
  for (r = 1; r <= nreq; r++) {
    ok = 0
    for (i = 1; i <= tail; i++) if (index(q[i], req[r]) && insn[q[i]] > 0) ok = 1
    if (!ok) {
      print "error: no reachable function named like " req[r] > "/dev/stderr"
      missing = 1
    }
  }
  print funcs " functions, " total " instructions reachable before main"
  if (missing || total == 0) exit 3
  if (badtotal > 0) {
    for (i = 1; i <= tail; i++) {
      u = q[i]
      if (nbad[u] > 0) print "error: " u " uses instructions above baseline x86-64:" badtext[u] > "/dev/stderr"
    }
    exit 1
  }
  exit 0
}
