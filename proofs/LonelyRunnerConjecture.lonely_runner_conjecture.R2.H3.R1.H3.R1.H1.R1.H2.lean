import OMAReductions.R_LonelyRunnerConjecture_lonely_runner_conjecture_R2_H3_R1_H3_R1_H1_R1

-- Step LonelyRunnerConjecture.lonely_runner_conjecture.R2.H3.R1.H3.R1.H1.R1.H2: hypothesis H2 of reduction LonelyRunnerConjecture.lonely_runner_conjecture.R2.H3.R1.H3.R1.H1.R1
-- Credit: @doncan-orozco

theorem OMA.solution : OMA.R_LonelyRunnerConjecture_lonely_runner_conjecture_R2_H3_R1_H3_R1_H1_R1.H2 := by
  intro w hni _ hsm
  exact absurd hsm.injective hni
