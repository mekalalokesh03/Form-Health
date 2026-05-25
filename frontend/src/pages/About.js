import React from 'react';
import {
  Container,
  Typography,
  Box,
  Grid,
  Card,
  CardContent,
  useTheme,
} from '@mui/material';
import VerifiedUserIcon from '@mui/icons-material/VerifiedUser';
import InsightsIcon from '@mui/icons-material/Insights';
import GroupIcon from '@mui/icons-material/Group';
import SupportAgentIcon from '@mui/icons-material/SupportAgent';
import ShoppingCartIcon from '@mui/icons-material/ShoppingCart';
import { motion } from 'framer-motion';
import { useTranslation } from 'react-i18next';

const About = () => {
  const { t } = useTranslation();
  const theme = useTheme();

  const strengths = [
    {
      title: t('about.values.ai_title'),
      description: t('about.values.ai_desc'),
      icon: <InsightsIcon sx={{ fontSize: 36, color: theme.palette.primary.main }} />,
    },
    {
      title: t('about.values.expertise_title'),
      description: t('about.values.expertise_desc'),
      icon: <VerifiedUserIcon sx={{ fontSize: 36, color: theme.palette.primary.main }} />,
    },
    {
      title: t('about.values.trust_title'),
      description: t('about.values.trust_desc'),
      icon: <GroupIcon sx={{ fontSize: 36, color: theme.palette.primary.main }} />,
    },
  ];

  const metrics = [
    {
      value: t('about.metrics.farmers_helped'),
      label: t('about.metrics.farmers_helped_label'),
    },
    {
      value: t('about.metrics.diseases_detected'),
      label: t('about.metrics.diseases_detected_label'),
    },
    {
      value: t('about.metrics.products_sourced'),
      label: t('about.metrics.products_sourced_label'),
    },
  ];

  const metricFeatures = [
    {
      title: t('about.metrics.features.ai'),
      description: t('about.metrics.features.ai_desc'),
      icon: <InsightsIcon sx={{ fontSize: 36, color: theme.palette.primary.main }} />,
    },
    {
      title: t('about.metrics.features.support'),
      description: t('about.metrics.features.support_desc'),
      icon: <SupportAgentIcon sx={{ fontSize: 36, color: theme.palette.primary.main }} />,
    },
    {
      title: t('about.metrics.features.marketplace'),
      description: t('about.metrics.features.marketplace_desc'),
      icon: <ShoppingCartIcon sx={{ fontSize: 36, color: theme.palette.primary.main }} />,
    },
  ];

  const team = [
    {
      name: t('about.team.member1.name'),
      role: t('about.team.member1.role'),
      bio: t('about.team.member1.bio'),
    },
    {
      name: t('about.team.member2.name'),
      role: t('about.team.member2.role'),
      bio: t('about.team.member2.bio'),
    },
    {
      name: t('about.team.member3.name'),
      role: t('about.team.member3.role'),
      bio: t('about.team.member3.bio'),
    },
  ];

  const testimonials = [
    {
      quote: t('about.testimonials.customer1.quote'),
      author: t('about.testimonials.customer1.name'),
      role: t('about.testimonials.customer1.role'),
    },
    {
      quote: t('about.testimonials.customer2.quote'),
      author: t('about.testimonials.customer2.name'),
      role: t('about.testimonials.customer2.role'),
    },
  ];

  return (
    <Box
      sx={{
        background: 'linear-gradient(180deg, #f5f5f5 0%, #ffffff 100%)',
        minHeight: '100vh',
        py: 8,
      }}
    >
      <Container maxWidth="lg">
        <Box sx={{ mb: 8 }}>
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5 }}
          >
            <Typography
              variant="h2"
              component="h1"
              align="center"
              gutterBottom
              sx={{
                mb: 2,
                fontWeight: 700,
                background: 'linear-gradient(45deg, #2196F3 30%, #21CBF3 90%)',
                backgroundClip: 'text',
                textFillColor: 'transparent',
                WebkitBackgroundClip: 'text',
                WebkitTextFillColor: 'transparent',
                textShadow: '0 2px 4px rgba(0,0,0,0.1)',
              }}
            >
              {t('about.title')}
            </Typography>
            <Typography
              variant="h6"
              align="center"
              color="text.secondary"
              sx={{
                mb: 6,
                maxWidth: '800px',
                mx: 'auto',
                lineHeight: 1.8,
                fontSize: '1.1rem',
                letterSpacing: '0.5px',
              }}
            >
              {t('about.description')}
            </Typography>
          </motion.div>

          <Grid container spacing={4} justifyContent="center">
            <Grid item xs={12} md={8}>
              <motion.div
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.5, delay: 0.2 }}
              >
                <Card
                  elevation={3}
                  sx={{
                    height: '100%',
                    transition: 'all 0.3s ease-in-out',
                    '&:hover': {
                      transform: 'translateY(-5px)',
                      boxShadow: theme.shadows[8],
                    },
                    background: 'linear-gradient(145deg, #ffffff 0%, #f5f5f5 100%)',
                    borderRadius: 2,
                  }}
                >
                  <CardContent sx={{ p: 4 }}>
                    <Typography
                      variant="h4"
                      gutterBottom
                      sx={{
                        fontWeight: 600,
                        color: theme.palette.primary.main,
                        mb: 3,
                        position: 'relative',
                        '&::after': {
                          content: '""',
                          position: 'absolute',
                          bottom: -8,
                          left: 0,
                          width: 60,
                          height: 3,
                          backgroundColor: theme.palette.primary.main,
                          borderRadius: 2,
                        },
                      }}
                    >
                      {t('about.mission')}
                    </Typography>
                    <Typography
                      variant="body1"
                      paragraph
                      sx={{ 
                        lineHeight: 1.8, 
                        mb: 2,
                        fontSize: '1.1rem',
                        color: 'text.primary',
                      }}
                    >
                      {t('about.mission_text')}
                    </Typography>
                    <Typography
                      variant="body1"
                      sx={{ 
                        lineHeight: 1.8,
                        fontSize: '1.1rem',
                        color: 'text.primary',
                      }}
                    >
                      {t('about.mission_text_2')}
                    </Typography>
                  </CardContent>
                </Card>
              </motion.div>
            </Grid>
          </Grid>

          <Box sx={{ mt: 8 }}>
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5, delay: 0.3 }}
            >
              <Typography
                variant="h4"
                align="center"
                sx={{ mb: 4, fontWeight: 700, color: theme.palette.text.primary }}
              >
                {t('about.vision')}
              </Typography>
            </motion.div>

            <Grid container spacing={3}>
              {strengths.map((item, index) => (
                <Grid item xs={12} md={4} key={index}>
                  <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.45, delay: 0.35 + index * 0.1 }}
                  >
                    <Card
                      elevation={2}
                      sx={{
                        p: 3,
                        borderRadius: 3,
                        height: '100%',
                        background: '#ffffff',
                        border: '1px solid rgba(33, 150, 243, 0.12)',
                      }}
                    >
                      <Box sx={{ mb: 3 }}>{item.icon}</Box>
                      <Typography
                        variant="h6"
                        gutterBottom
                        sx={{ fontWeight: 700, mb: 2 }}
                      >
                        {item.title}
                      </Typography>
                      <Typography variant="body2" color="text.secondary">
                        {item.description}
                      </Typography>
                    </Card>
                  </motion.div>
                </Grid>
              ))}
            </Grid>
          </Box>

          <Box sx={{ mt: 10, py: 4, bgcolor: 'background.default', borderRadius: 3 }}>
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5, delay: 0.45 }}
            >
              <Typography
                variant="h4"
                align="center"
                sx={{ mb: 2, fontWeight: 700, color: theme.palette.text.primary }}
              >
                {t('about.metrics.header')}
              </Typography>
              <Typography
                variant="body1"
                align="center"
                color="text.secondary"
                sx={{ mb: 4, maxWidth: 700, mx: 'auto' }}
              >
                {t('about.metrics.subheader')}
              </Typography>
            </motion.div>

            <Grid container spacing={3}>
              {metrics.map((metric, index) => (
                <Grid item xs={12} md={4} key={index}>
                  <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.45, delay: 0.5 + index * 0.1 }}
                  >
                    <Card
                      elevation={1}
                      sx={{
                        p: 4,
                        borderRadius: 3,
                        textAlign: 'center',
                        background: '#ffffff',
                      }}
                    >
                      <Typography variant="h3" component="p" sx={{ fontWeight: 700, mb: 1 }}>
                        {metric.value}
                      </Typography>
                      <Typography variant="subtitle1" color="text.secondary">
                        {metric.label}
                      </Typography>
                    </Card>
                  </motion.div>
                </Grid>
              ))}
            </Grid>

            <Box sx={{ mt: 6 }}>
              <Grid container spacing={3}>
                {metricFeatures.map((feature, index) => (
                  <Grid item xs={12} md={4} key={index}>
                    <motion.div
                      initial={{ opacity: 0, y: 20 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ duration: 0.45, delay: 0.55 + index * 0.1 }}
                    >
                      <Card
                        elevation={0}
                        sx={{
                          p: 3,
                          borderRadius: 3,
                          textAlign: 'center',
                          bgcolor: '#f9fbff',
                          border: '1px solid rgba(33, 150, 243, 0.12)',
                        }}
                      >
                        <Box sx={{ mb: 2 }}>{feature.icon}</Box>
                        <Typography variant="h6" sx={{ fontWeight: 700, mb: 1 }}>
                          {feature.title}
                        </Typography>
                        <Typography variant="body2" color="text.secondary">
                          {feature.description}
                        </Typography>
                      </Card>
                    </motion.div>
                  </Grid>
                ))}
              </Grid>
            </Box>
          </Box>

          <Box sx={{ mt: 10, mb: 4, borderBottom: '1px solid rgba(0,0,0,0.08)', opacity: 0.7 }} />

          <Box sx={{ mt: 10 }}>
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5, delay: 0.45 }}
            >
              <motion.div
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45, delay: 0.55 }}
              >
                <Typography
                  variant="subtitle1"
                  align="center"
                  color="text.secondary"
                  sx={{ mb: 1, textTransform: 'uppercase', letterSpacing: '0.2em' }}
                >
                  {t('about.team_transition')}
                </Typography>
              </motion.div>
              <motion.div
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45, delay: 0.6 }}
              >
                <Typography
                  variant="h4"
                  align="center"
                  sx={{ mb: 2, fontWeight: 700, color: theme.palette.text.primary }}
                >
                  {t('about.team_header')}
                </Typography>
              </motion.div>
              <Typography
                variant="body1"
                align="center"
                color="text.secondary"
                sx={{ mb: 4, maxWidth: 700, mx: 'auto' }}
              >
                {t('about.team_subtitle')}
              </Typography>
            </motion.div>

            <Grid container spacing={3}>
              {team.map((member, index) => (
                <Grid item xs={12} md={4} key={index}>
                  <motion.div
                    initial={{ opacity: 0, y: 20, scale: 0.98 }}
                    animate={{ opacity: 1, y: 0, scale: 1 }}
                    transition={{ duration: 0.45, delay: 0.5 + index * 0.1 }}
                  >
                    <Card
                      elevation={2}
                      sx={{
                        p: 3,
                        borderRadius: 3,
                        height: '100%',
                        background: '#ffffff',
                        border: '1px solid rgba(0,0,0,0.08)',
                      }}
                    >
                      <Typography variant="h6" sx={{ fontWeight: 700, mb: 1 }}>
                        {member.name}
                      </Typography>
                      <Typography variant="subtitle2" sx={{ color: theme.palette.primary.main, mb: 2 }}>
                        {member.role}
                      </Typography>
                      <Typography variant="body2" color="text.secondary">
                        {member.bio}
                      </Typography>
                    </Card>
                  </motion.div>
                </Grid>
              ))}
            </Grid>
          </Box>

          <Box sx={{ mt: 10, mb: 6 }}>
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5, delay: 0.6 }}
            >
              <Typography
                variant="h4"
                align="center"
                sx={{ mb: 2, fontWeight: 700, color: theme.palette.text.primary }}
              >
                {t('about.testimonials.header')}
              </Typography>
              <Typography
                variant="body1"
                align="center"
                color="text.secondary"
                sx={{ mb: 4, maxWidth: 700, mx: 'auto' }}
              >
                {t('about.testimonials.subheader')}
              </Typography>
            </motion.div>

            <Grid container spacing={3}>
              {testimonials.map((item, index) => (
                <Grid item xs={12} md={6} key={index}>
                  <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.45, delay: 0.65 + index * 0.1 }}
                  >
                    <Card
                      elevation={1}
                      sx={{
                        p: 3,
                        borderRadius: 3,
                        height: '100%',
                        background: '#ffffff',
                        border: '1px solid rgba(0,0,0,0.05)',
                      }}
                    >
                      <Typography variant="body1" sx={{ mb: 3 }}>
                        “{item.quote}”
                      </Typography>
                      <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>
                        {item.author}
                      </Typography>
                      <Typography variant="body2" color="text.secondary">
                        {item.role}
                      </Typography>
                    </Card>
                  </motion.div>
                </Grid>
              ))}
            </Grid>
          </Box>
        </Box>
      </Container>
    </Box>
  );
};

export default About;
