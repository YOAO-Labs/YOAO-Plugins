const EVENT_TITLES = Object.assign(Object.create(null), {
  "task.approved": { zh: "任务审核通过", en: "Task approved" },
  "task.rejected": { zh: "任务被驳回", en: "Task rejected" },
  "task.reopened": { zh: "任务已重新打开", en: "Task reopened" },
  "batch.rejected": { zh: "批次被驳回", en: "Batch rejected" },
  "batch.review_reopened": {
    zh: "批次重新进入审核",
    en: "Batch review reopened",
  },
  "batch.admin_locked": { zh: "批次已被锁定", en: "Batch locked" },
  "batch.admin_unlocked": { zh: "批次已解锁", en: "Batch unlocked" },
  "batch.unarchived": { zh: "批次已取消归档", en: "Batch unarchived" },
  "feedback.reply_created": {
    zh: "反馈收到新回复",
    en: "New feedback reply",
  },
  "feedback.status_changed": {
    zh: "反馈状态变更",
    en: "Feedback status changed",
  },
  "feedback.comment_mentioned": {
    zh: "任务讨论中提到了你",
    en: "Mentioned in task discussion",
  },
  "annotation.comment_mentioned": {
    zh: "标注评论中提到了你",
    en: "Mentioned in annotation comment",
  },
  "bug_report.commented": {
    zh: "Bug 反馈收到新评论",
    en: "New bug report comment",
  },
  "bug_report.reopened": { zh: "Bug 反馈已重开", en: "Bug report reopened" },
  "bug_report.status_changed": {
    zh: "Bug 反馈状态更新",
    en: "Bug report status changed",
  },
  "failed_prediction.retry.started": {
    zh: "失败预测开始重试",
    en: "Prediction retry started",
  },
  "failed_prediction.retry.succeeded": {
    zh: "失败预测重试成功",
    en: "Prediction retry succeeded",
  },
  "failed_prediction.retry.failed": {
    zh: "失败预测重试失败",
    en: "Prediction retry failed",
  },
  "export.ready": { zh: "导出已完成", en: "Export ready" },
  "export.failed": { zh: "导出失败", en: "Export failed" },
  "job.completed": {
    zh: "后台任务已完成",
    en: "Background job completed",
  },
  "job.failed": { zh: "后台任务失败", en: "Background job failed" },
  "job.cancelled": { zh: "后台任务已取消", en: "Background job cancelled" },
});

export function escapeMarkdown(value) {
  return String(value).replace(/([\\`*_{}[\]()#+\-.!|>~])/g, "\\$1");
}

function isEnglish(locale) {
  return typeof locale === "string" && locale.toLowerCase().startsWith("en");
}

function resolveActionUrl(publicBaseUrl, actionUrl) {
  if (
    !publicBaseUrl ||
    typeof actionUrl !== "string" ||
    !actionUrl.startsWith("/")
  ) {
    return null;
  }
  if (
    actionUrl.startsWith("//") ||
    /[\x00-\x1f\x7f\s]/.test(actionUrl) ||
    /(?:^|\/)\.\.(?:\/|$)/.test(actionUrl)
  ) {
    return null;
  }
  return `${publicBaseUrl}${actionUrl}`;
}

function buildSummaryLine(event, data, en) {
  const parts = [];
  if (typeof data.task_display_id === "string" && data.task_display_id) {
    parts.push(
      en
        ? `Task ${escapeMarkdown(data.task_display_id)}`
        : `任务 ${escapeMarkdown(data.task_display_id)}`,
    );
  } else if (
    typeof data.batch_display_id === "string" &&
    data.batch_display_id
  ) {
    parts.push(
      en
        ? `Batch ${escapeMarkdown(data.batch_display_id)}`
        : `批次 ${escapeMarkdown(data.batch_display_id)}`,
    );
  } else if (typeof data.display_id === "string" && data.display_id) {
    parts.push(escapeMarkdown(data.display_id));
  } else if (typeof data.kind === "string" && data.kind) {
    parts.push(
      en
        ? `Job ${escapeMarkdown(data.kind)}`
        : `作业 ${escapeMarkdown(data.kind)}`,
    );
  }

  if (typeof data.project_name === "string" && data.project_name) {
    parts.push(
      en
        ? `Project ${escapeMarkdown(data.project_name)}`
        : `项目 ${escapeMarkdown(data.project_name)}`,
    );
  } else if (
    typeof data.project_display_id === "string" &&
    data.project_display_id
  ) {
    parts.push(
      en
        ? `Project ${escapeMarkdown(data.project_display_id)}`
        : `项目 ${escapeMarkdown(data.project_display_id)}`,
    );
  }

  if (typeof data.reject_reason_type === "string" && data.reject_reason_type) {
    parts.push(
      en
        ? `Reason: ${escapeMarkdown(data.reject_reason_type)}`
        : `原因分类：${escapeMarkdown(data.reject_reason_type)}`,
    );
  }
  if (typeof data.to_status === "string" && data.to_status) {
    const transition =
      typeof data.from_status === "string" && data.from_status
        ? `${escapeMarkdown(data.from_status)} → ${escapeMarkdown(data.to_status)}`
        : escapeMarkdown(data.to_status);
    parts.push(en ? `Status: ${transition}` : `状态：${transition}`);
  }
  if (typeof data.actor_name === "string" && data.actor_name) {
    parts.push(
      en
        ? `By ${escapeMarkdown(data.actor_name)}`
        : `操作人：${escapeMarkdown(data.actor_name)}`,
    );
  }

  if (parts.length === 0) {
    return en
      ? `Event ${escapeMarkdown(event)}`
      : `事件 ${escapeMarkdown(event)}`;
  }
  return parts.join(" · ");
}

export function buildNotificationMessage({
  envelope,
  locale,
  publicBaseUrl = "",
}) {
  const en = isEnglish(locale);
  const meta = Object.hasOwn(EVENT_TITLES, envelope.event)
    ? EVENT_TITLES[envelope.event]
    : {
        zh: `YOAO 通知：${envelope.event}`,
        en: `YOAO notification: ${envelope.event}`,
      };
  const title = en ? meta.en : meta.zh;
  const data =
    envelope.data && typeof envelope.data === "object" ? envelope.data : {};
  const summary = buildSummaryLine(envelope.event, data, en);
  const actionUrl = resolveActionUrl(publicBaseUrl, data.action_url);
  const buttonText = actionUrl
    ? data.target_type === "task" ||
      data.target_type === "feedback" ||
      data.target_type === "annotation_comment"
      ? en
        ? "Open Workbench"
        : "打开工作台"
      : en
        ? "View in YOAO"
        : "在 YOAO 中查看"
    : null;
  const text = [
    `### ${escapeMarkdown(title)}`,
    "",
    summary,
    "",
    `> YOAO · ${escapeMarkdown(envelope.event)} · ${escapeMarkdown(envelope.occurred_at)}`,
  ].join("\n");

  return { title, text, actionUrl, buttonText };
}

export function buildVerifyAddressMessage({ locale, verificationId }) {
  const en = isEnglish(locale);
  const title = en
    ? "YOAO DingTalk Notification Verification"
    : "YOAO 钉钉通知地址验证";
  const bodyLine = en
    ? "Your DingTalk account is now connected to YOAO notifications."
    : "你的钉钉账号已成功连通 YOAO 外部通知通道。";
  const text = [
    `### ${escapeMarkdown(title)}`,
    "",
    bodyLine,
    "",
    `> verification\\_id: ${escapeMarkdown(verificationId)}`,
  ].join("\n");

  return { title, text, actionUrl: null, buttonText: null };
}
