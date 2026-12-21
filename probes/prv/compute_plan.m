// Print Core ML compute-unit routing plan for a compiled .mlmodelc.
// Usage: compute_plan <model.mlmodelc> [all|cpuAndNeuralEngine|cpuOnly|cpuAndGPU]
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>

static NSString *devName(id d) {
    if (!d) return @"nil";
    if ([d isKindOfClass:[MLNeuralEngineComputeDevice class]]) return @"ANE";
    if ([d isKindOfClass:[MLGPUComputeDevice class]]) return @"GPU";
    if ([d isKindOfClass:[MLCPUComputeDevice class]]) return @"CPU";
    return NSStringFromClass([d class]);
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc < 2) { printf("usage: compute_plan <model.mlmodelc> [units]\n"); return 2; }
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
        if (argc >= 3) {
            NSString *u = [NSString stringWithUTF8String:argv[2]];
            if ([u isEqualToString:@"all"]) cfg.computeUnits = MLComputeUnitsAll;
            else if ([u isEqualToString:@"cpuAndNeuralEngine"]) cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
            else if ([u isEqualToString:@"cpuOnly"]) cfg.computeUnits = MLComputeUnitsCPUOnly;
            else if ([u isEqualToString:@"cpuAndGPU"]) cfg.computeUnits = MLComputeUnitsCPUAndGPU;
        }
        __block BOOL done = NO;
        [MLComputePlan loadContentsOfURL:url configuration:cfg completionHandler:^(MLComputePlan *plan, NSError *error) {
            if (error) { printf("error: %s\n", [[error description] UTF8String]); done = YES; return; }
            if (!plan) { printf("no plan\n"); done = YES; return; }
            MLModelStructureProgram *program = plan.modelStructure.program;
            if (!program) { printf("not an ML Program\n"); done = YES; return; }
            for (NSString *fname in program.functions) {
                MLModelStructureProgramFunction *fn = program.functions[fname];
                printf("function %s: %lu operations\n", [fname UTF8String], (unsigned long)[fn.block.operations count]);
                for (MLModelStructureProgramOperation *op in fn.block.operations) {
                    MLComputePlanDeviceUsage *usage = [plan computeDeviceUsageForMLProgramOperation:op];
                    NSMutableArray *sup = [NSMutableArray array];
                    for (id d in usage.supportedComputeDevices) [sup addObject:devName(d)];
                    MLComputePlanCost *cost = [plan estimatedCostOfMLProgramOperation:op];
                    printf("  op %s preferred=%s supported=[%s] cost=%.3f\n",
                           [op.operatorName UTF8String], [devName(usage.preferredComputeDevice) UTF8String],
                           [[sup componentsJoinedByString:@","] UTF8String], cost ? cost.weight : 0.0);
                }
            }
            done = YES;
        }];
        while (!done) [[NSRunLoop currentRunLoop] runMode:NSDefaultRunLoopMode beforeDate:[NSDate dateWithTimeIntervalSinceNow:0.05]];
    }
    return 0;
}
