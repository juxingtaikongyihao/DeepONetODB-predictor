% 云图总览 - DEEPONET
% Load: 12.00 MPa
% Z-axis: Vertical
% 改进的网格生成

clear; clc; close all;

fprintf('\n========================================\n');
fprintf('DEEPONET Results Visualization\n');
fprintf('Load: 12.00 MPa\n');
fprintf('Z-axis: Vertical (Height)\n');
fprintf('Improved Mesh Generation\n');
fprintf('========================================\n\n');

fprintf('Available Plots:\n');
fprintf('  1. Von Mises Stress\n');
fprintf('  2. Max Principal Stress\n');
fprintf('  3. Min Principal Stress\n');
fprintf('  4. Mid Principal Stress\n');
fprintf('  5. Pressure\n');
fprintf('  6. Mises Strain\n');
fprintf('  7. Max Principal Strain\n');
fprintf('  8. Min Principal Strain\n');
fprintf('  9. Mid Principal Strain\n');
fprintf('  0. Generate All\n');
fprintf('========================================\n');

choice = input('\nSelect [0-9]: ', 's');

switch choice
    case '1'
        plot_deeponet_stress_vonMises;
    case '2'
        plot_deeponet_stress_maxPrincipal;
    case '3'
        plot_deeponet_stress_minPrincipal;
    case '4'
        plot_deeponet_stress_midPrincipal;
    case '5'
        plot_deeponet_stress_pressure;
    case '6'
        plot_deeponet_strain_mises;
    case '7'
        plot_deeponet_strain_maxPrincipal;
    case '8'
        plot_deeponet_strain_minPrincipal;
    case '9'
        plot_deeponet_strain_midPrincipal;
    case '0'
        fprintf('\nGenerating all plots...\n');
        fprintf('  • Generating stress_vonMises...\n');
        plot_deeponet_stress_vonMises;
        pause(0.5);
        fprintf('  • Generating stress_maxPrincipal...\n');
        plot_deeponet_stress_maxPrincipal;
        pause(0.5);
        fprintf('  • Generating stress_minPrincipal...\n');
        plot_deeponet_stress_minPrincipal;
        pause(0.5);
        fprintf('  • Generating stress_midPrincipal...\n');
        plot_deeponet_stress_midPrincipal;
        pause(0.5);
        fprintf('  • Generating stress_pressure...\n');
        plot_deeponet_stress_pressure;
        pause(0.5);
        fprintf('  • Generating strain_mises...\n');
        plot_deeponet_strain_mises;
        pause(0.5);
        fprintf('  • Generating strain_maxPrincipal...\n');
        plot_deeponet_strain_maxPrincipal;
        pause(0.5);
        fprintf('  • Generating strain_minPrincipal...\n');
        plot_deeponet_strain_minPrincipal;
        pause(0.5);
        fprintf('  • Generating strain_midPrincipal...\n');
        plot_deeponet_strain_midPrincipal;
        pause(0.5);
        fprintf('\n✓ All plots generated!\n');
    otherwise
        fprintf('\n⚠ Invalid selection\n');
end
