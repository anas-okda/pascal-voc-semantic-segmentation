import numpy as np
import plotly.express as px
import pandas as pd
import plotly.graph_objects as go


def report_from_cm(cm, class_names):
    cm = cm.detach().double().cpu()
    tp = cm.diag()
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    support = cm.sum(1)

    precision = tp / (tp + fp).clamp(min=1)
    recall    = tp / (tp + fn).clamp(min=1)
    f1        = 2 * tp / (2 * tp + fp + fn).clamp(min=1)
    iou       = tp / (tp + fp + fn).clamp(min=1)

    foreground_recall = tp[1:].sum() / cm[1:, :].sum()
    foreground_precision = tp[1:].sum() / cm[:, 1:].sum()
    fn_background = fn[0]
    print(f'foreground_recall = {foreground_recall}\nforeground_precision = {foreground_precision}\nfn_background = {fn_background}')

    iou_np = iou.numpy()
    order = iou_np.argsort()
    names = [class_names[i] for i in order]
    vals = iou_np[order]
    miou = float(iou_np.mean())

    fig = go.Figure(go.Bar(x=names, y=vals, text=[f"{v:.2f}" for v in vals], textposition='outside'))
    fig.add_hline(y=miou, line_dash='dash', line_color='red',
                  annotation_text=f"mIoU = {miou:.3f}", annotation_position="top left")
    fig.update_layout(
        title='Per-class IoU',
        yaxis=dict(title='IoU', range=[0, 1.05]),
        xaxis=dict(tickangle=-90),
        width=850, height=450,
    )
    fig.show()

    df = pd.DataFrame({
        'precision': precision.numpy(), 'recall': recall.numpy(),
        'f1': f1.numpy(), 'IoU': iou_np, 'support': support.long().numpy(),
    }, index=class_names)
    print(df.round(3).to_string())
    print(f"\nmIoU: {miou:.4f} | pixel acc: {(tp.sum()/cm.sum()).item():.4f}")
