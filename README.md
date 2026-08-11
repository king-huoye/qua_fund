# 基金量化实验室

**公开访问：** [fund-signal-lab-huoye.ssw-yejing.chatgpt.site](https://fund-signal-lab-huoye.ssw-yejing.chatgpt.site)

一个面向学习与研究的基金量化分析项目。仓库同时保留原始 Python/Flask 桌面与 Web 版本，并新增可公开托管的 Cloudflare Worker 版本。

## 公开版功能

- 按基金代码或名称搜索公募基金
- 自动获取公开历史净值与最新净值
- 计算 MA20/MA60、MACD、RSI、年化波动率、夏普比率和最大回撤
- 将趋势、动能、波动和回撤归一为 0—100 观察评分
- 支持最多 8 只基金的组合分析、持仓加权与 CSV 导出
- 无需注册；组合和持仓只保存在访问者自己的浏览器中
- 响应式设计，支持手机、平板和桌面端

## 目录结构

```text
site/       公开部署版（React + vinext + Cloudflare Worker）
量化/       原始 Python、Flask 与 PyQt 版本
```

## 本地运行公开版

```bash
cd site
npm install
npm run dev
```

生产构建：

```bash
npm run build
```

## 数据与隐私

公开版只读取公开基金数据，不包含券商登录、交易执行或用户账户系统。用户录入的持仓金额和盈亏通过 `localStorage` 保存在当前浏览器，不会作为账户数据上传。

## 重要说明

项目输出基于历史公开净值，可能存在延迟、缺失或第三方接口不可用的情况，仅用于个人学习、策略研究和信息展示，不构成收益承诺、基金推荐或投资建议。
