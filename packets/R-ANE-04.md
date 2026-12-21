```text
id:         R-ANE-04
level:      L4
module:     ix-apple-private
status:     partial
owner:      —
depends:    —
produces:   ANE hardware identity facts; limits table still open
acceptance: Max tensor dims, on-chip SRAM, weight size per program, resident program count [S]+[M]
branch:     pk/R-ANE-04
```

## Findings
- `_ANEDeviceInfo` read-only queries [M]: hasANE=YES, numANEs=1, numANECores=16, aneArchitectureType=h16g, aneBoardType=272, aneSubType=h16, aneSubTypeAndVariant=h16c, aneSubTypeVariant=g, productName=macOS, buildVersion=25F84, isInternalBuild=NO, isVirtualMachine=NO.
- Limits (max tensor dims, SRAM size, weight size per compiled program, number of resident programs) not measured yet; requires binary-search compile tests/primary sources.
- Details: `probes/results/ANE.md`, `probes/results/private/ANE.deviceinfo.txt`.
