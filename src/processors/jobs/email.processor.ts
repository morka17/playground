import { Job } from 'bullmq';
import emailService from '../../lib/email-service';
import envConfig from '../../config/env.config';
import { EmailJobData } from '../../core/types/email.types';
import prisma from '../../lib/prisma';
import { renderEmailTemplate } from '../../utils/templates/email.template';
import { logger } from '../../utils/utils.logger';
import { generateSecureOTP } from '../../utils/utils.otp';

export async function sendEmailProcessor(job: Job<EmailJobData>): Promise<void> {
  const { to, subject, type } = job.data;

  let html = '';

  try {
    if (type === 'VERIFY_EMAIL') {
      const verificationToken = generateSecureOTP(6);
      const verificationTokenExpiry = new Date();
      verificationTokenExpiry.setMinutes(
        verificationTokenExpiry.getMinutes() + Number(envConfig.verificationTokenExpiry)
      );
      const user = await prisma.user.update({ where: { email: to }, data: { verificationToken, verificationTokenExpiry } });

      html = renderEmailTemplate('email-verification', {
        name: user.firstName + " " + user.lastName,
        code: verificationToken,
        expiryMinutes: envConfig.verificationTokenExpiry!,
        year: new Date().getFullYear().toString(),
      });
    } else if (type === 'RESET_PASSWORD') {
      const resetPasswordToken = generateSecureOTP(6);
      const resetPasswordExpiry = new Date();
      resetPasswordExpiry.setMinutes(resetPasswordExpiry.getMinutes() + Number(envConfig.resetPasswordExpiry));
      const user = await prisma.user.update({ where: { email: to }, data: { resetPasswordToken, resetPasswordExpiry } });

      html = renderEmailTemplate('forgot-password', {
        name: user.firstName + ' ' + user.lastName,
        code: resetPasswordToken,
        expiryMinutes: envConfig.resetPasswordExpiry!,
        year: new Date().getFullYear().toString(),
      });
    } else {
      // generic email supports raw html passed in job
      html = job.data.html ?? '';
    }

    await emailService.send({
      to,
      from: `${envConfig.notificationFromName} <${envConfig.notificationEmail}>`,
      subject,
      html,
    });
  } catch (error: any) {
    console.error('Email processor error:', error);
    logger.error("Email processor error", error)
    throw error;
  }
} 