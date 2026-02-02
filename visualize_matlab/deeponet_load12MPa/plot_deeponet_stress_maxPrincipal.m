% Max Principal Stress - DEEPONET
% Load: 12.00 MPa
% Z-axis: Vertical (Height)
% 改进的网格生成算法

clear; clc; close all;

%% 加载数据
fprintf('====================================\n');
fprintf('加载数据...\n');
data = load('deeponet_stress_maxPrincipal_load12MPa.mat');

fprintf('模型: DEEPONET\n');
fprintf('载荷: %.2f MPa\n', data.load);
fprintf('节点数: %d\n', length(data.X));
fprintf('\n坐标范围:\n');
fprintf('  X: [%.2f, %.2f] (范围: %.2f)\n', min(data.X), max(data.X), max(data.X)-min(data.X));
fprintf('  Y: [%.2f, %.2f] (范围: %.2f)\n', min(data.Y), max(data.Y), max(data.Y)-min(data.Y));
fprintf('  Z: [%.2f, %.2f] (范围: %.2f) ↑垂直\n', min(data.Z), max(data.Z), max(data.Z)-min(data.Z));
fprintf('====================================\n\n');

%% 创建图形
figure('Name', 'Max Principal Stress', ...
       'Position', [100, 100, 1400, 1000], ...
       'Color', 'white');


%% 使用真实单元连接生成网格
elements = data.elements;
tri_faces = [];

fprintf('处理网格单元...\n');
for i = 1:size(elements, 1)
    elem = elements(i, :);
    elem = elem(elem > 0);  % 移除填充的0
    n = length(elem);

    % 根据单元类型生成三角形面
    if n == 3
        % 三角形单元
        tri_faces = [tri_faces; elem];
    elseif n == 4
        % 四面体单元 - 4个三角形面
        tri_faces = [tri_faces; 
                     elem([1 2 3]); 
                     elem([1 2 4]); 
                     elem([2 3 4]); 
                     elem([1 3 4])];
    elseif n == 6
        % 6节点三角形单元（二次单元）- 使用角节点
        tri_faces = [tri_faces; elem([1 2 3])];
    elseif n == 8
        % 六面体单元 - 12个三角形面（6个面，每面2个三角形）
        tri_faces = [tri_faces;
                     elem([1 2 3]); elem([1 3 4]);  % 底面
                     elem([5 6 7]); elem([5 7 8]);  % 顶面
                     elem([1 2 6]); elem([1 6 5]);  % 前面
                     elem([3 4 8]); elem([3 8 7]);  % 后面
                     elem([1 4 8]); elem([1 8 5]);  % 左面
                     elem([2 3 7]); elem([2 7 6])]; % 右面
    elseif n == 10
        % 10节点四面体（二次单元）- 使用角节点
        tri_faces = [tri_faces;
                     elem([1 2 3]);
                     elem([1 2 4]);
                     elem([2 3 4]);
                     elem([1 3 4])];
    elseif n == 20
        % 20节点六面体（二次单元）- 使用角节点
        tri_faces = [tri_faces;
                     elem([1 2 3]); elem([1 3 4]);
                     elem([5 6 7]); elem([5 7 8]);
                     elem([1 2 6]); elem([1 6 5]);
                     elem([3 4 8]); elem([3 8 7]);
                     elem([1 4 8]); elem([1 8 5]);
                     elem([2 3 7]); elem([2 7 6])];
    end
end

% 移除无效面
valid_faces = all(tri_faces > 0, 2);
tri_faces = tri_faces(valid_faces, :);

fprintf('✓ 生成 %d 个三角形面\n', size(tri_faces, 1));

% 绘制网格
h = trisurf(tri_faces, data.X, data.Y, data.Z, data.data, ...
        'EdgeColor', 'none', ...
        'FaceColor', 'interp', ...
        'FaceLighting', 'gouraud');


%% 渲染设置
if isgraphics(h, 'surface') || isgraphics(h, 'patch')
    set(h, 'AmbientStrength', 0.5);
    set(h, 'DiffuseStrength', 0.6);
    set(h, 'SpecularStrength', 0.4);
    set(h, 'SpecularExponent', 20);
    set(h, 'BackFaceLighting', 'reverselit');
end

%% 色标设置
colormap(jet);
caxis([min(data.data), max(data.data)]);
cb = colorbar;
cb.Label.String = 'Max Principal Stress (MPa)';
cb.Label.FontSize = 12;
cb.Label.FontWeight = 'bold';

%% 标题和标签
title('Max Principal Stress - Load: 12.00 MPa', 'FontSize', 16, 'FontWeight', 'bold');
xlabel('X', 'FontSize', 14, 'FontWeight', 'bold');
ylabel('Y', 'FontSize', 14, 'FontWeight', 'bold');
zlabel('Z (Vertical ↑)', 'FontSize', 14, 'FontWeight', 'bold', 'Color', [0 0.5 0]);

%% 视角��置（Z轴垂直向上）
view(3);
axis equal vis3d tight;
set(gca, 'ZDir', 'normal');
view(37.5, 30);  % 等轴测视角

%% 网格和外观
grid on;
box on;
set(gca, 'BoxStyle', 'full', 'LineWidth', 1.2);
set(gca, 'Color', [0.95 0.95 0.97]);
set(gca, 'FontSize', 11);
set(gca, 'GridAlpha', 0.3);
set(gca, 'GridColor', [0.3 0.3 0.3]);

%% 光照
lighting gouraud;
material dull;
camlight('headlight');
camlight('right');
camlight('left');
light('Position', [0 0 1], 'Style', 'infinite', 'Color', [0.8 0.8 0.8]);

%% 交互控制
rotate3d on;
zoom on;

%% 工具栏快捷按钮
toolbar = findall(gcf, 'Type', 'uitoolbar');
if ~isempty(toolbar)
    % 创建图标数据
    icon_iso = repmat(reshape([0.2 0.4 0.8], 1, 1, 3), 16, 16);
    icon_front = repmat(reshape([0.8 0.2 0.2], 1, 1, 3), 16, 16);
    icon_side = repmat(reshape([0.2 0.8 0.2], 1, 1, 3), 16, 16);
    icon_top = repmat(reshape([0.8 0.8 0.2], 1, 1, 3), 16, 16);

    uipushtool(toolbar(1), 'CData', icon_iso, ...
        'TooltipString', 'Isometric View (37.5°, 30°)', ...
        'ClickedCallback', @(~,~) view(37.5, 30));
    uipushtool(toolbar(1), 'CData', icon_front, ...
        'TooltipString', 'Front View (0°, 0°)', ...
        'ClickedCallback', @(~,~) view(0, 0));
    uipushtool(toolbar(1), 'CData', icon_side, ...
        'TooltipString', 'Side View (90°, 0°)', ...
        'ClickedCallback', @(~,~) view(90, 0));
    uipushtool(toolbar(1), 'CData', icon_top, ...
        'TooltipString', 'Top View (0°, 90°)', ...
        'ClickedCallback', @(~,~) view(0, 90));
end

%% 坐标轴参考箭头
hold on;
ax_scale = 0.12;
origin = [min(data.X), min(data.Y), min(data.Z)];

% X轴（红色）
quiver3(origin(1), origin(2), origin(3), ...
        (max(data.X)-min(data.X))*ax_scale, 0, 0, ...
        'r', 'LineWidth', 3, 'MaxHeadSize', 0.5);
text(origin(1) + (max(data.X)-min(data.X))*(ax_scale+0.03), origin(2), origin(3), ...
     'X', 'FontSize', 14, 'FontWeight', 'bold', 'Color', 'r');

% Y轴（蓝色）
quiver3(origin(1), origin(2), origin(3), ...
        0, (max(data.Y)-min(data.Y))*ax_scale, 0, ...
        'b', 'LineWidth', 3, 'MaxHeadSize', 0.5);
text(origin(1), origin(2) + (max(data.Y)-min(data.Y))*(ax_scale+0.03), origin(3), ...
     'Y', 'FontSize', 14, 'FontWeight', 'bold', 'Color', 'b');

% Z轴（绿色，加粗表示垂直）
quiver3(origin(1), origin(2), origin(3), ...
        0, 0, (max(data.Z)-min(data.Z))*ax_scale, ...
        'g', 'LineWidth', 4, 'MaxHeadSize', 0.5);
text(origin(1), origin(2), origin(3) + (max(data.Z)-min(data.Z))*(ax_scale+0.03), ...
     'Z↑', 'FontSize', 16, 'FontWeight', 'bold', 'Color', [0 0.6 0]);
hold off;

%% 统计信息
fprintf('\n========================================\n');
fprintf('Max Principal Stress 统计\n');
fprintf('========================================\n');
fprintf('  最小值: %.6e MPa\n', min(data.data));
fprintf('  最大值: %.6e MPa\n', max(data.data));
fprintf('  平均值: %.6e MPa\n', mean(data.data));
fprintf('  中位数: %.6e MPa\n', median(data.data));
fprintf('  标准差: %.6e MPa\n', std(data.data));
fprintf('========================================\n');
fprintf('\n✓ 三维云图显示完成！\n');
fprintf('\n提示: 使用鼠标旋转查看不同角度\n');
