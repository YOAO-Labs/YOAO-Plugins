FROM node:22-alpine

LABEL io.yoao.plugin.manifest='{"manifest_schema":"yoao-extension-manifest/v1","extension_point":"notification_channel","plugin_id":"yoao-wecom-dm","version":"1.0.0","display_name":"企业微信应用通知（支持个人微信）","description":"通过企业微信自建应用向已绑定成员 UserID 的平台成员发送脱敏任务与作业通知卡片，开启企业微信「微信插件」后可在个人微信直接接收。","homepage":"https://github.com/YOAO-Labs/YOAO-Plugins/tree/main/plugins/notification-channel/wecom-dm","publisher":"YOAO Labs","license":"MIT","protocol_version":"yoao-notification-channel/v1","entrypoint":["node","/app/src/server.mjs"],"capabilities":["deliver","verify_address"],"resource":{"memory_mb":128},"extension":{"channel_id":"wecom_dm","address_schema":{"type":"object","additionalProperties":false,"required":["userid"],"properties":{"userid":{"type":"string","title":"企业微信成员 UserID","description":"企业微信通讯录中的成员账号 UserID（开启企业微信「微信插件」后可在个人微信直接接收消息）。","placeholder":"ZhangSan","minLength":1,"maxLength":64}}},"config_schema":{"type":"object","additionalProperties":false,"required":["corp_id","agent_id","corp_secret"],"properties":{"corp_id":{"type":"string","title":"企业 ID（CorpID）","description":"企业微信管理后台「我的企业」中的企业 ID。","env":"WECOM_CORP_ID","placeholder":"wwxxxxxxxxxxxxxxxx","minLength":4,"maxLength":128},"agent_id":{"type":"string","title":"自建应用 AgentId","description":"企业微信自建应用详情页中的数字 AgentId。","env":"WECOM_AGENT_ID","placeholder":"1000002","minLength":1,"maxLength":32},"corp_secret":{"type":"string","title":"自建应用 Secret","description":"企业微信自建应用密钥，由部署节点以只读密钥文件注入。","env":"WECOM_CORP_SECRET","secret":true,"file_env":"WECOM_CORP_SECRET_FILE","minLength":8,"maxLength":256},"public_base_url":{"type":"string","title":"YOAO 平台访问根地址","description":"用于生成卡片中的任务跳转链接。","env":"YOAO_PUBLIC_BASE_URL","placeholder":"https://yoao.example.com","default_from_host":"public_base_url","maxLength":255}}},"allowed_egress_hosts":["qyapi.weixin.qq.com"]}}'

WORKDIR /app
COPY package.json manifest.json ./
COPY src ./src

ENV NODE_ENV=production \
    YOAO_CHANNEL_HOST=0.0.0.0 \
    YOAO_CHANNEL_PORT=8090

USER node
EXPOSE 8090

ENTRYPOINT ["node", "/app/src/server.mjs"]
